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

// The mixed Galerkin problem of BEMProblem (solve_galerkin_mixed()), apart
// from the rest of the class for its size: the unknowns and their
// constraints, the datum, the operators through the FMM or dense matrices,
// the Calderon preconditioner, GMRES, the errors and the indicators of the
// adaptive refinement.

#include <deal.II/base/timer.h>

#include <array>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <vector>

#include "../include/bem_problem.h"
#include "../include/cellwise_function.h"
#include "../include/galerkin_calderon_fmm_operator.h"
#include "../include/galerkin_panel_pair_integrator.h"
#include "../include/inexact_gmres.h"
#include "../include/mixed_calderon_preconditioner.h"
#include "mapping_hanging_constraints.h"

using namespace std;

namespace
{
  // The control of an iteration that every process runs on its own copy of
  // whole vectors: the copies may differ by rounding, and the processes, which
  // take part in every product, have to stop at the same step, that of the
  // residual of the first process.
  template <typename Control>
  class CollectiveControl : public Control
  {
  public:
    template <typename... Arguments>
    CollectiveControl(const MPI_Comm comm, const Arguments &...arguments)
      : Control(arguments...)
      , mpi_communicator(comm)
    {}

    SolverControl::State
    check(const unsigned int step, const double value) override
    {
      return Control::check(step,
                            Utilities::MPI::broadcast(mpi_communicator, value));
    }

  private:
    const MPI_Comm mpi_communicator;
  };
} // namespace

template <int dim>
void
BEMProblem<dim>::factorize_mixed_system(
  const std::vector<char>                    &kind,
  const std::vector<types::global_dof_index> &master,
  const std::vector<char>                    &robin,
  const Vector<double>                       &robin_coefficient,
  const Vector<double>                       &robin_coefficient_imag,
  const SparseMatrix<double>                 &mass,
  const IndexSet                             &owned,
  const double                                k_sign)
{
  using Complex                   = std::complex<double>;
  const types::global_dof_index n = owned.size();
  Timer                         timer(mpi_communicator, true);
  const bool                    helmholtz = kernel_type == "helmholtz";

  // The columns of the matrices, dense and with the same pattern.
  const auto &column_map = mixed_single_layer.trilinos_matrix().ColMap();
  std::vector<types::global_dof_index> columns(column_map.NumMyElements());
  for (unsigned int c = 0; c < columns.size(); ++c)
    columns[c] = column_map.GID64(c);
  const auto view = [&](const TrilinosWrappers::SparseMatrix &matrix,
                        const types::global_dof_index         i) {
    const Epetra_CrsMatrix &epetra    = matrix.trilinos_matrix();
    int                     n_entries = 0;
    double                 *values    = nullptr;
    int                    *indices   = nullptr;
    const int               ierr      = epetra.ExtractMyRowView(
      epetra.LRID(static_cast<long long int>(i)), n_entries, values, indices);
    AssertThrow(ierr == 0 && n_entries == static_cast<int>(n),
                ExcInternalError());
    return std::make_pair(static_cast<const double *>(values),
                          static_cast<const int *>(indices));
  };

  // The rows of the potentials need K^T: the own rows of the transpose, one
  // after the other, from the columns of K on the other processes.
  const std::vector<IndexSet> owned_by =
    Utilities::MPI::all_gather(mpi_communicator, owned);
  std::vector<unsigned int> owner(n);
  std::vector<std::size_t>  position(n);
  for (unsigned int process = 0; process < owned_by.size(); ++process)
    {
      std::size_t k = 0;
      for (const auto i : owned_by[process])
        {
          owner[i]    = process;
          position[i] = k++;
        }
    }
  const std::size_t n_owned   = owned.n_elements();
  const auto        transpose = [&](const TrilinosWrappers::SparseMatrix &K) {
    std::vector<int> send_counts(n_mpi_processes),
      send_offsets(n_mpi_processes), receive_counts(n_mpi_processes),
      receive_offsets(n_mpi_processes);
    AssertThrow(n_owned * n <=
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
                ExcMessage("Too many entries in a message."));
    for (unsigned int q = 0, sent = 0, received = 0; q < n_mpi_processes; ++q)
      {
        send_counts[q] = receive_counts[q] = n_owned * owned_by[q].n_elements();
        send_offsets[q]    = sent;
        receive_offsets[q] = received;
        sent += send_counts[q];
        received += receive_counts[q];
      }
    std::vector<double> send(n_owned * n), receive(n_owned * n);
    // For the process q, my rows one after the other, each at its columns.
    for (const auto e : owned)
      {
        const auto [values, indices] = view(K, e);
        for (types::global_dof_index c = 0; c < n; ++c)
          {
            const types::global_dof_index i = columns[indices[c]];
            const unsigned int            q = owner[i];
            send[send_offsets[q] + position[e] * owned_by[q].n_elements() +
                 position[i]]               = values[c];
          }
      }
    const int ierr = MPI_Alltoallv(send.data(),
                                   send_counts.data(),
                                   send_offsets.data(),
                                   MPI_DOUBLE,
                                   receive.data(),
                                   receive_counts.data(),
                                   receive_offsets.data(),
                                   MPI_DOUBLE,
                                   mpi_communicator);
    AssertThrowMPI(ierr);
    for (types::global_dof_index e = 0; e < n; ++e)
      for (std::size_t k = 0; k < n_owned; ++k)
        send[k * n + e] =
          receive[receive_offsets[owner[e]] + position[e] * n_owned + k];
    return send;
  };
  const std::vector<double> transposed = transpose(mixed_double_layer);
  const std::vector<double> transposed_imag =
    helmholtz ? transpose(mixed_double_layer_imag) : std::vector<double>();

  // Add the row of the operators of the index e, the flux of the Robin part
  // eliminated: V and -K for a flux, k K^T and W for a potential.
  const auto coefficient = [&](const types::global_dof_index j) {
    return robin[j] ? Complex(robin_coefficient[j], robin_coefficient_imag[j]) :
                      Complex();
  };
  std::vector<Complex> flux_entries(n), potential_entries(n);
  const auto           add_row = [&](const types::global_dof_index e,
                           std::vector<Complex>         &row) {
    const bool is_flux = kind[e] == 0;
    const auto fill = [&](const TrilinosWrappers::SparseMatrix &matrix,
                          const Complex                         factor,
                          std::vector<Complex>                 &entries,
                          const bool                            add) {
      const auto [values, indices] = view(matrix, e);
      for (types::global_dof_index c = 0; c < n; ++c)
        {
          Complex &entry = entries[columns[indices[c]]];
          entry = (add ? entry : Complex()) + factor * values[c];
        }
    };
    if (is_flux)
      {
        fill(mixed_single_layer, 1.0, flux_entries, false);
        fill(mixed_double_layer, -k_sign, potential_entries, false);
        if (helmholtz)
          {
            fill(mixed_single_layer_imag, Complex(0, 1), flux_entries, true);
            fill(mixed_double_layer_imag,
                 Complex(0, -k_sign),
                 potential_entries,
                 true);
          }
      }
    else
      {
        const std::size_t begin = position[e] * n;
        for (types::global_dof_index j = 0; j < n; ++j)
          flux_entries[j] =
            k_sign * Complex(transposed[begin + j],
                             helmholtz ? transposed_imag[begin + j] : 0.0);
        fill(mixed_hypersingular, 1.0, potential_entries, false);
        if (helmholtz)
          fill(mixed_hypersingular_imag,
               Complex(0, 1),
               potential_entries,
               true);
        for (auto entry = mass.begin(e); entry != mass.end(e); ++entry)
          potential_entries[entry->column()] +=
            0.5 * entry->value() * coefficient(entry->column());
      }
    for (types::global_dof_index j = 0; j < n; ++j)
      if (kind[j] == 0)
        row[j] += flux_entries[j];
      else if (kind[j] == 1)
        row[master[j]] +=
          potential_entries[j] - coefficient(j) * flux_entries[j];
  };

  // The row of a free potential collects those of the copies tied to it,
  // which other processes may own.
  std::map<types::global_dof_index, std::vector<types::global_dof_index>> tied;
  using Row = std::pair<types::global_dof_index, std::vector<Complex>>;
  std::map<unsigned int, std::vector<Row>> to_send;
  for (const auto e : owned)
    if (kind[e] == 1 && master[e] != e)
      {
        if (owner[master[e]] == this_mpi_process)
          tied[master[e]].push_back(e);
        else
          {
            std::vector<Complex> row(n);
            add_row(e, row);
            to_send[owner[master[e]]].emplace_back(master[e], std::move(row));
          }
      }
  std::map<types::global_dof_index, std::vector<Complex>> received;
  for (const auto &[process, rows] :
       Utilities::MPI::some_to_some(mpi_communicator, to_send))
    for (const auto &[i, values] : rows)
      {
        std::vector<Complex> &sum = received[i];
        sum.resize(n);
        for (types::global_dof_index j = 0; j < n; ++j)
          sum[j] += values[j];
      }

  dense_lu.factorize(
    owned,
    dense_lu_single_precision,
    [&](const types::global_dof_index i, std::vector<Complex> &row) {
      if (kind[i] == 2 || master[i] != i)
        {
          row[i] = 1.0;
          return;
        }
      add_row(i, row);
      if (const auto copies = tied.find(i); copies != tied.end())
        for (const auto e : copies->second)
          add_row(e, row);
      if (const auto others = received.find(i); others != received.end())
        for (types::global_dof_index j = 0; j < n; ++j)
          row[j] += others->second[j];
    });
  pcout << "Dense LU of the mixed Galerkin matrix: " << n << " unknowns, "
        << (dense_lu_single_precision ? "single" : "double") << " precision, "
        << dense_lu.memory_consumption() * 1e-9 << " GB, " << timer.wall_time()
        << " s" << std::endl;
}



template <int dim>
void
BEMProblem<dim>::solve_galerkin_mixed(
  const std::vector<TrilinosWrappers::MPI::Vector *> &phi,
  const std::vector<TrilinosWrappers::MPI::Vector *> &dphi_dn,
  const std::vector<const Function<dim> *>           &potential,
  const std::vector<const Function<dim> *>           &gradient)
{
  if constexpr (dim == 3)
    {
      // One part for a real problem, two for the real and the imaginary
      // part of a complex one: vectors of all parts, one after the other.
      const unsigned int n_parts = phi.size();
      AssertThrow((n_parts == 1 || n_parts == 2) && dphi_dn.size() == n_parts &&
                    potential.size() == n_parts && gradient.size() == n_parts,
                  ExcMessage("The mixed Galerkin problem has one part, or "
                             "two for a complex problem."));
      const std::string part_name[2] = {n_parts == 2 ? ", real part" : "",
                                        ", imaginary part"};
      AssertThrow(solution_method == "Direct" || solution_method == "FMA",
                  ExcMessage("The mixed Galerkin problem needs Solution "
                             "method = Direct or FMA."));
      AssertThrow((dynamic_cast<const FE_Q<dim - 1, dim> *>(fe.get()) !=
                   nullptr),
                  ExcMessage("The mixed Galerkin problem needs continuous "
                             "elements, Finite Element type = FEQ."));
      if (linear_solver == "MUMPS")
        pcout << "Linear solver = MUMPS is not available for the mixed "
                 "Galerkin problem: it is solved with GMRES"
              << std::endl;
      if (preconditioner_type == "Calderon" ||
          preconditioner_type == "CalderonDual")
        pcout << "Preconditioner = " << preconditioner_type
              << " is that of the Dirichlet problem; the mixed one takes "
                 "Mixed Galerkin preconditioner = "
              << mixed_galerkin_preconditioner << std::endl;
      const auto                    start = std::chrono::steady_clock::now();
      const types::global_dof_index n_original = dh.n_dofs();
      const unsigned int            k          = fe->dofs_per_cell;

      AffineConstraints<double> hanging_node_constraints;
      if (exact_geometry)
        ExactGeometry::make_mapping_hanging_node_constraints(
          *mapping, dh, hanging_node_constraints);
      else
        DoFTools::make_hanging_node_constraints(dh, hanging_node_constraints);
      // Before the chains are resolved, every hanging node depends on the
      // nodes of its coarse cell only.
      AffineConstraints<double> coarse_cell_constraints;
      coarse_cell_constraints.copy_from(hanging_node_constraints);
      hanging_node_constraints.close();

      const auto is_dirichlet_cell = [&](const auto &cell) {
        return std::find(comp_dom.dirichlet_boundary_ids.begin(),
                         comp_dom.dirichlet_boundary_ids.end(),
                         cell->material_id()) !=
               comp_dom.dirichlet_boundary_ids.end();
      };

      // A degree of freedom on cells of both parts gets a second index for
      // the Neumann cells: there the flux of the Dirichlet side and the
      // potential of the Neumann side are different functions, as at a
      // double node of the mesh, and the copy is treated as one.
      std::vector<char> original_on_dirichlet(n_original, 0),
        original_on_neumann(n_original, 0);
      std::vector<types::global_dof_index> cell_dofs(k);
      for (const auto &cell : dh.active_cell_iterators())
        {
          cell->get_dof_indices(cell_dofs);
          for (const auto i : cell_dofs)
            (is_dirichlet_cell(cell) ? original_on_dirichlet :
                                       original_on_neumann)[i] = 1;
        }
      std::vector<types::global_dof_index> copy_of(n_original,
                                                   numbers::invalid_dof_index);
      types::global_dof_index              n = n_original;
      for (types::global_dof_index i = 0; i < n_original; ++i)
        if (original_on_dirichlet[i] && original_on_neumann[i])
          copy_of[i] = n++;
      const types::global_dof_index        n_interface = n - n_original;
      std::vector<types::global_dof_index> original(n);
      for (types::global_dof_index e = 0; e < n; ++e)
        original[e] = e;
      for (types::global_dof_index i = 0; i < n_original; ++i)
        if (copy_of[i] != numbers::invalid_dof_index)
          original[copy_of[i]] = i;
      const auto neumann_index = [&](const types::global_dof_index i) {
        return copy_of[i] != numbers::invalid_dof_index ? copy_of[i] : i;
      };
      std::vector<std::vector<types::global_dof_index>> cell_indices(
        dh.get_triangulation().n_active_cells());
      for (const auto &cell : dh.active_cell_iterators())
        {
          auto &indices = cell_indices[cell->active_cell_index()];
          indices.resize(k);
          cell->get_dof_indices(indices);
          if (!is_dirichlet_cell(cell))
            for (auto &i : indices)
              i = neumann_index(i);
        }

      // The coarse cell of every hanging node.
      std::vector<unsigned int> coarse_cell_of(n_original,
                                               numbers::invalid_unsigned_int);
      {
        std::vector<types::global_dof_index> face_dofs(fe->dofs_per_face);
        for (const auto &cell : dh.active_cell_iterators())
          for (const unsigned int f : cell->face_indices())
            if (!cell->at_boundary(f) && cell->face(f)->has_children())
              for (unsigned int c = 0; c < cell->face(f)->n_children(); ++c)
                {
                  cell->face(f)->child(c)->get_dof_indices(face_dofs);
                  for (const auto i : face_dofs)
                    if (hanging_node_constraints.is_constrained(i))
                      coarse_cell_of[i] = cell->active_cell_index();
                }
      }

      // Mixed Galerkin flux space = edges: the flux jumps where the normal
      // does, so the cells around a node on a sharp edge get an index for
      // each side of the edge, as at the double nodes of a mesh that has
      // them. On the Dirichlet part the flux of the two sides is then two
      // unknowns; on the Neumann part the datum has two values, and the
      // potential is the same on the copies.
      const bool        break_at_edges = mixed_galerkin_flux_space == "edges";
      std::vector<char> free_of_coarse_cell(n, 0);
      if (break_at_edges)
        {
          // The conormals of the two sides at the middle of an edge are
          // opposite where the surface is smooth.
          const QMidpoint<dim - 2>   middle;
          FEFaceValues<dim - 1, dim> face_a(*mapping,
                                            *fe,
                                            middle,
                                            update_normal_vectors),
            face_b(*mapping, *fe, middle, update_normal_vectors);
          FESubfaceValues<dim - 1, dim> subface_a(*mapping,
                                                  *fe,
                                                  middle,
                                                  update_normal_vectors);
          const double                  smooth =
            std::cos(mixed_galerkin_flux_edge_angle * numbers::PI / 180.);
          // Groups of pairs of a cell and one of its nodes: those of cells
          // joined by a smooth edge, or on both sides of a part, are one.
          std::vector<unsigned int> group(cell_indices.size() * k);
          std::iota(group.begin(), group.end(), 0U);
          const auto root = [&](unsigned int a) {
            while (group[a] != a)
              a = group[a] = group[group[a]];
            return a;
          };
          const auto join = [&](const unsigned int a, const unsigned int b) {
            for (unsigned int i = 0; i < k; ++i)
              for (unsigned int j = 0; j < k; ++j)
                if (cell_indices[a][i] == cell_indices[b][j])
                  {
                    const unsigned int first       = root(a * k + i),
                                       second      = root(b * k + j);
                    group[std::max(first, second)] = std::min(first, second);
                  }
          };
          // The hanging nodes at sharp edges of the Dirichlet part, with
          // their fine cells: the flux there does not follow the coarse
          // cell. On the Neumann part the potential does, and the flux is
          // left continuous across the edges with hanging nodes.
          std::set<std::pair<unsigned int, types::global_dof_index>> loose;
          std::vector<types::global_dof_index> face_dofs(fe->dofs_per_face);
          for (const auto &cell : dh.active_cell_iterators())
            for (const unsigned int f : cell->face_indices())
              {
                if (cell->at_boundary(f) || cell->neighbor_is_coarser(f))
                  continue;
                const unsigned int a         = cell->active_cell_index();
                const bool         dirichlet = is_dirichlet_cell(cell);
                if (!cell->face(f)->has_children())
                  {
                    const auto neighbor = cell->neighbor(f);
                    if (neighbor->active_cell_index() < a ||
                        is_dirichlet_cell(neighbor) != dirichlet)
                      continue;
                    face_a.reinit(cell, f);
                    face_b.reinit(neighbor, cell->neighbor_of_neighbor(f));
                    if (-(face_a.normal_vector(0) * face_b.normal_vector(0)) >=
                        smooth)
                      join(a, neighbor->active_cell_index());
                    continue;
                  }
                for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
                  {
                    const auto child = cell->neighbor_child_on_subface(f, s);
                    if (is_dirichlet_cell(child) != dirichlet)
                      continue;
                    subface_a.reinit(cell, f, s);
                    face_b.reinit(child, cell->neighbor_of_neighbor(f));
                    if (!dirichlet || -(subface_a.normal_vector(0) *
                                        face_b.normal_vector(0)) >= smooth)
                      {
                        join(a, child->active_cell_index());
                        continue;
                      }
                    cell->face(f)->child(s)->get_dof_indices(face_dofs);
                    for (const auto i : face_dofs)
                      if (hanging_node_constraints.is_constrained(i))
                        loose.emplace(child->active_cell_index(), i);
                  }
              }
          // The first group of each index keeps it.
          std::map<unsigned int, types::global_dof_index> index_of_group;
          std::vector<char>                               taken(n, 0);
          const types::global_dof_index                   n_before = n;
          for (auto &indices : cell_indices)
            for (unsigned int j = 0; j < k; ++j)
              {
                const unsigned int c =
                  static_cast<unsigned int>(&indices - cell_indices.data());
                const types::global_dof_index i = indices[j];
                const auto [it, first] =
                  index_of_group.try_emplace(root(c * k + j), i);
                if (first && taken[i])
                  {
                    it->second = n++;
                    original.push_back(original[i]);
                    free_of_coarse_cell.push_back(0);
                  }
                taken[i]   = 1;
                indices[j] = it->second;
                if (loose.count({c, original[i]}) > 0)
                  free_of_coarse_cell[it->second] = 1;
              }
          pcout << "Mixed Galerkin problem: flux broken at the edges of more "
                   "than "
                << mixed_galerkin_flux_edge_angle << " degrees, "
                << n - n_before << " degrees of freedom more" << std::endl;
        }
      // All the indices at a degree of freedom of the mesh, and the one of
      // a cell.
      std::vector<std::vector<types::global_dof_index>> indices_at(n_original);
      for (types::global_dof_index e = 0; e < n; ++e)
        indices_at[original[e]].push_back(e);
      const auto index_on_cell = [&](const unsigned int            c,
                                     const types::global_dof_index i) {
        for (const auto e : cell_indices[c])
          if (original[e] == i)
            return e;
        AssertThrow(false, ExcInternalError());
        return numbers::invalid_dof_index;
      };
      const auto indices_of = [&](const auto &cell) -> const auto & {
        return cell_indices[cell->active_cell_index()];
      };
      std::vector<char> on_dirichlet(n, 0), on_neumann(n, 0);
      for (const auto &cell : dh.active_cell_iterators())
        for (const auto e : indices_of(cell))
          (is_dirichlet_cell(cell) ? on_dirichlet : on_neumann)[e] = 1;

      // The Robin part: on its cells the potential is unknown, as on the
      // Neumann part, and the flux is g/b - (a/b) u, from the values at the
      // nodes of BoundaryConditions::prepare_robin_datastructs(). A node of
      // Neumann and Robin cells is a Neumann node.
      const auto is_robin_cell = [&](const auto &cell) {
        return std::find(comp_dom.robin_boundary_ids.begin(),
                         comp_dom.robin_boundary_ids.end(),
                         cell->material_id()) !=
               comp_dom.robin_boundary_ids.end();
      };
      std::vector<char> on_neumann_cell(n, 0), on_robin_cell(n, 0);
      for (const auto &cell : dh.active_cell_iterators())
        if (!is_dirichlet_cell(cell))
          for (const auto e : indices_of(cell))
            (is_robin_cell(cell) ? on_robin_cell : on_neumann_cell)[e] = 1;

      // The hanging nodes, on each side in the indices of that side. A
      // hanging node on the interface whose coarse cell lies on the other
      // part is not hanging for its own side: on the Dirichlet side the flux
      // there is a free unknown, since the flux is continuous on the
      // Dirichlet part only; on the Neumann side the potential is fixed by
      // the Dirichlet datum, the trace of the coarse Dirichlet cell at the
      // node, with the weights of the constraint.
      AffineConstraints<double> constraints;
      std::vector<
        std::pair<types::global_dof_index,
                  std::vector<std::pair<types::global_dof_index, double>>>>
                        interface_known;
      std::vector<char> forced_known(n, 0);
      // The part of the coarse cell of every hanging node: 1 Dirichlet,
      // 0 Neumann.
      std::vector<signed char> coarse_part(n_original, -1);
      for (types::global_dof_index i = 0; i < n_original; ++i)
        if (coarse_cell_of[i] != numbers::invalid_unsigned_int)
          coarse_part[i] =
            on_dirichlet[cell_indices[coarse_cell_of[i]][0]] ? 1 : 0;
      // The degrees of freedom of the Neumann side on the interface: on the
      // edges of Neumann cells to Dirichlet cells, also where the Dirichlet
      // cells are finer and a node of the coarse edge belongs to no
      // Dirichlet cell. The potential there is fixed by the datum.
      {
        std::vector<types::global_dof_index> face_dofs(fe->dofs_per_face);
        for (const auto &cell : dh.active_cell_iterators())
          if (!is_dirichlet_cell(cell))
            for (const unsigned int f : cell->face_indices())
              {
                if (cell->at_boundary(f))
                  continue;
                bool touches = false;
                if (cell->face(f)->has_children())
                  {
                    for (unsigned int c = 0; c < cell->face(f)->n_children();
                         ++c)
                      if (is_dirichlet_cell(
                            cell->neighbor_child_on_subface(f, c)))
                        touches = true;
                  }
                else if (is_dirichlet_cell(cell->neighbor(f)))
                  touches = true;
                if (!touches)
                  continue;
                cell->face(f)->get_dof_indices(face_dofs);
                for (const auto i : face_dofs)
                  for (const auto e : indices_at[i])
                    if (!on_dirichlet[e])
                      forced_known[e] = 1;
              }
      }
      for (types::global_dof_index e = 0; e < n; ++e)
        {
          const types::global_dof_index i = original[e];
          if (!hanging_node_constraints.is_constrained(i))
            continue;
          const bool neumann_side = !on_dirichlet[e];
          const bool crosses =
            coarse_part[i] >= 0 && coarse_part[i] != (neumann_side ? 0 : 1);
          // The copies at sharp edges take the values of the copy of the
          // coarse cell, for which the chains of hanging nodes are resolved
          // by close() below.
          std::vector<std::pair<types::global_dof_index, double>> entries =
            *(break_at_edges ? coarse_cell_constraints :
                               hanging_node_constraints)
               .get_constraint_entries(i);
          for (auto &[m, c] : entries)
            m = break_at_edges           ? index_on_cell(coarse_cell_of[i], m) :
                neumann_side && !crosses ? neumann_index(m) :
                                           m;
          if (crosses)
            {
              if (neumann_side)
                {
                  interface_known.emplace_back(e, entries);
                  forced_known[e] = 1;
                }
              continue;
            }
          if (free_of_coarse_cell[e])
            continue;
          constraints.add_line(e);
          constraints.add_entries(e, entries);
          constraints.set_inhomogeneity(
            e, hanging_node_constraints.get_inhomogeneity(i));
        }
      constraints.close();

      // The role of every index: the flux on the Dirichlet part, the
      // potential on the Neumann part. Where copies meet, at double nodes of
      // the mesh or at the copies above, the potential is continuous: equal
      // to the Dirichlet datum next to the Dirichlet part, the same on all
      // copies elsewhere; the flux may differ on the two sides.
      enum Role
      {
        flux,
        free_potential,
        tied_potential,
        known_potential,
        hanging
      };
      std::vector<Role>                    role(n);
      std::vector<types::global_dof_index> master(n);
      unsigned int                         counts[5] = {0, 0, 0, 0, 0};
      for (types::global_dof_index e = 0; e < n; ++e)
        {
          master[e] = e;
          if (on_dirichlet[e])
            role[e] = flux;
          else
            {
              bool next_to_dirichlet = false;
              for (const auto o : double_nodes_set[original[e]])
                for (const auto m : indices_at[o])
                  if (on_dirichlet[m])
                    next_to_dirichlet = true;
                  else
                    master[e] = std::min(master[e], m);
              role[e] = next_to_dirichlet || forced_known[e] ? known_potential :
                        master[e] == e                       ? free_potential :
                                                               tied_potential;
              if (role[e] == known_potential)
                master[e] = e;
            }
          // Hanging nodes follow from the others: the matrices are condensed
          // and their values distributed at the end.
          if (constraints.is_constrained(e))
            {
              role[e]   = hanging;
              master[e] = e;
            }
          ++counts[role[e]];
        }
      pcout << "Mixed Galerkin problem: " << counts[flux]
            << " flux unknowns on the Dirichlet part, "
            << counts[free_potential] << " potential unknowns on the Neumann "
            << "part, " << counts[tied_potential] << " tied double nodes, "
            << counts[known_potential]
            << " potential values fixed by the Dirichlet datum, of which "
            << n_interface << " on degrees of freedom of both parts, "
            << counts[hanging] << " hanging nodes" << std::endl;

      // The nodes of the Robin part, with a/b and g/b there; for a complex
      // problem a/b is complex, the coupling of the two parts, and g/b has a
      // real and an imaginary part.
      std::vector<char> robin(n, 0);
      unsigned int      n_robin_unknowns = 0;
      for (types::global_dof_index e = 0; e < n; ++e)
        if (on_robin_cell[e] && !on_neumann_cell[e] &&
            (role[e] == free_potential || role[e] == tied_potential ||
             role[e] == known_potential))
          {
            robin[e] = 1;
            n_robin_unknowns += role[e] == free_potential;
          }
      const bool has_robin =
        std::find(robin.begin(), robin.end(), 1) != robin.end();
      Vector<double> robin_coefficient(n), robin_coefficient_imag(n);
      std::vector<Vector<double>> robin_datum(n_parts, Vector<double>(n));
      if (has_robin)
        {
          AssertThrow(robin_matrix_diagonal.size() == n_original &&
                        robin_rhs.size() == n_original &&
                        (n_parts == 1 ||
                         (robin_matrix_diagonal_imag.size() == n_original &&
                          robin_rhs_imag.size() == n_original)),
                      ExcMessage("The Robin data are not prepared."));
          const Vector<double> coefficient(robin_matrix_diagonal),
            datum(robin_rhs);
          Vector<double> coefficient_imag, datum_imag;
          if (n_parts == 2)
            {
              coefficient_imag = robin_matrix_diagonal_imag;
              datum_imag       = robin_rhs_imag;
            }
          for (types::global_dof_index e = 0; e < n; ++e)
            if (robin[e])
              {
                robin_coefficient[e] = coefficient[original[e]];
                robin_datum[0][e]    = datum[original[e]];
                if (n_parts == 2)
                  {
                    robin_coefficient_imag[e] = coefficient_imag[original[e]];
                    robin_datum[1][e]         = datum_imag[original[e]];
                  }
              }
          pcout << "Mixed Galerkin problem: " << n_robin_unknowns
                << " of the potential unknowns on the Robin part";
          if (n_parts == 2)
            pcout << ", largest imaginary part of a/b "
                  << robin_coefficient_imag.linfty_norm();
          pcout << std::endl;
        }
      // The flux (a/b) u of the Robin part, at the nodes where the function
      // takes u, in the complex product for two parts.
      const auto robin_product = [&](const std::vector<Vector<double>> &u,
                                     const auto                        &where) {
        std::vector<Vector<double>> r(n_parts, Vector<double>(n));
        for (types::global_dof_index e = 0; e < n; ++e)
          if (robin[e] && where(e))
            {
              r[0][e] = robin_coefficient[e] * u[0][e];
              if (n_parts == 2)
                {
                  r[0][e] -= robin_coefficient_imag[e] * u[1][e];
                  r[1][e] = robin_coefficient_imag[e] * u[0][e] +
                            robin_coefficient[e] * u[1][e];
                }
            }
        return r;
      };

      // The data: the Dirichlet datum interpolated at the nodes of the
      // Dirichlet part and at the copies next to it, the Neumann datum
      // projected in L2 on the Neumann part. The mass matrix of the whole
      // surface serves the identity terms.
      // With the data of the exact surface on the mesh, data and errors are
      // taken at the points, and with the normals, of the projected mapping.
      std::shared_ptr<Mapping<dim - 1, dim>> data_mapping_owner;
      const Mapping<dim - 1, dim>           *data_mapping = &*mapping;
      if (boundary_data_on_exact_surface && !exact_geometry)
        {
          data_mapping_owner = make_exact_geometry_mapping();
          data_mapping       = data_mapping_owner.get();
          pcout << "Mixed Galerkin problem: boundary data and errors at the "
                   "points of the exact surface"
                << std::endl;
        }
      std::vector<Point<dim>> original_points(n_original);
      DoFTools::map_dofs_to_support_points<dim - 1, dim>(*data_mapping,
                                                         dh,
                                                         original_points);
      const auto point = [&](const types::global_dof_index e) {
        return original_points[original[e]];
      };
      // The potential of the slot of each node: at a node of the Dirichlet
      // part, and at its copies and double nodes next to it, that of its
      // Dirichlet cells; elsewhere that of any of its cells.
      std::vector<std::vector<const Function<dim> *>> potential_at(n_parts);
      std::vector<Vector<double>> u_data(n_parts, Vector<double>(n)),
        g_data(n_parts, Vector<double>(n));
      for (unsigned int p = 0; p < n_parts; ++p)
        {
          potential_at[p].assign(n, potential[p]);
          std::vector<const Function<dim> *> dirichlet_potential_at(n_original,
                                                                    nullptr);
          for (const auto &cell : dh.active_cell_iterators())
            {
              const Function<dim> &piece = on_cell(*potential[p], cell);
              for (const auto e : indices_of(cell))
                potential_at[p][e] = &piece;
              if (is_dirichlet_cell(cell))
                {
                  cell->get_dof_indices(cell_dofs);
                  for (const auto i : cell_dofs)
                    dirichlet_potential_at[i] = &piece;
                }
            }
          for (types::global_dof_index e = 0; e < n; ++e)
            for (const auto o : double_nodes_set[original[e]])
              if (dirichlet_potential_at[o] != nullptr)
                {
                  potential_at[p][e] = dirichlet_potential_at[o];
                  break;
                }
          for (types::global_dof_index e = 0; e < n; ++e)
            if (role[e] == flux || role[e] == known_potential)
              u_data[p][e] = potential_at[p][e]->value(point(e));
          constraints.distribute(u_data[p]);
        }

      DynamicSparsityPattern dsp(n, n);
      for (const auto &cell : dh.active_cell_iterators())
        constraints.add_entries_local_to_global(indices_of(cell), dsp, false);
      SparsityPattern pattern;
      pattern.copy_from(dsp);
      const QGauss<dim - 1>  quadrature(fe->degree + 3);
      FEValues<dim - 1, dim> values(*mapping,
                                    *fe,
                                    quadrature,
                                    update_values | update_normal_vectors |
                                      update_quadrature_points |
                                      update_JxW_values);
      FEValues<dim - 1, dim> data_values(*data_mapping,
                                         *fe,
                                         quadrature,
                                         update_normal_vectors |
                                           update_quadrature_points);
      const bool             separate_data = data_mapping != &*mapping;
      // The mass matrix of the cells of one part, and the projection of the
      // normal trace of the gradient of the part p on them.
      const auto project_flux = [&](const bool            on_dirichlet_part,
                                    SparseMatrix<double> *whole_mass,
                                    const unsigned int    p,
                                    const bool potential_values = false) {
        SparseMatrix<double> part_mass(pattern);
        Vector<double>       part_rhs(n), result(n);
        FullMatrix<double>   local(k, k);
        Vector<double>       local_rhs(k);
        Vector<double>       g(dim);
        for (const auto &cell : dh.active_cell_iterators())
          {
            values.reinit(cell);
            const FEValues<dim - 1, dim> &data =
              separate_data ? (data_values.reinit(cell), data_values) : values;
            local     = 0;
            local_rhs = 0;
            for (unsigned int q = 0; q < quadrature.size(); ++q)
              {
                double flux_value = 0;
                if (potential_values)
                  flux_value = on_cell(*potential[p], cell)
                                 .value(data.quadrature_point(q));
                else
                  {
                    on_cell(*gradient[p], cell)
                      .vector_value(data.quadrature_point(q), g);
                    for (unsigned int d = 0; d < dim; ++d)
                      flux_value += g[d] * data.normal_vector(q)[d];
                  }
                for (unsigned int i = 0; i < k; ++i)
                  {
                    for (unsigned int j = 0; j < k; ++j)
                      local(i, j) += values.shape_value(i, q) *
                                     values.shape_value(j, q) * values.JxW(q);
                    local_rhs(i) +=
                      values.shape_value(i, q) * flux_value * values.JxW(q);
                  }
              }
            if (whole_mass != nullptr)
              constraints.distribute_local_to_global(local,
                                                     indices_of(cell),
                                                     *whole_mass);
            if (on_dirichlet_part ?
                  is_dirichlet_cell(cell) :
                  !is_dirichlet_cell(cell) && !is_robin_cell(cell))
              constraints.distribute_local_to_global(
                local, local_rhs, indices_of(cell), part_mass, part_rhs);
          }
        for (types::global_dof_index e = 0; e < n; ++e)
          if (!(on_dirichlet_part ? on_dirichlet[e] : on_neumann_cell[e]))
            part_mass.set(e, e, 1.0);
        SolverControl control(1000, 1e-14 * part_rhs.l2_norm() + 1e-300);
        SolverCG<Vector<double>>               cg(control);
        PreconditionSSOR<SparseMatrix<double>> ssor;
        ssor.initialize(part_mass, 1.2);
        cg.solve(part_mass, result, part_rhs, ssor);
        constraints.distribute(result);
        return result;
      };
      SparseMatrix<double> mass(pattern);
      for (unsigned int p = 0; p < n_parts; ++p)
        {
          g_data[p] = project_flux(false, p == 0 ? &mass : nullptr, p);
          // The Dirichlet datum on the Dirichlet part by its L2 projection
          // instead of its interpolant; the copies on the Neumann side of the
          // interface take the value of the node of the Dirichlet part at
          // the same point, so that the potential stays continuous across it.
          if (mixed_galerkin_dirichlet_datum == "projection")
            {
              const Vector<double> projected =
                project_flux(true, nullptr, p, true);
              std::map<std::array<long long, dim>, double> at_point;
              const auto key = [&](const Point<dim> &x) {
                std::array<long long, dim> k;
                for (unsigned int d = 0; d < dim; ++d)
                  k[d] = std::llround(x[d] * 1e9);
                return k;
              };
              for (types::global_dof_index e = 0; e < n; ++e)
                if (role[e] == flux)
                  {
                    u_data[p][e]            = projected[e];
                    at_point[key(point(e))] = projected[e];
                  }
              for (types::global_dof_index e = 0; e < n; ++e)
                if (role[e] == known_potential)
                  {
                    const auto twin = at_point.find(key(point(e)));
                    if (twin != at_point.end())
                      u_data[p][e] = twin->second;
                  }
              constraints.distribute(u_data[p]);
              if (p == 0)
                pcout << "Mixed Galerkin problem: Dirichlet datum by its L2 "
                         "projection"
                      << std::endl;
            }
          // The potential at the hanging nodes of the Neumann side of the
          // interface: the datum of the coarse Dirichlet cell at the node.
          for (const auto &[e, entries] : interface_known)
            {
              double value = 0;
              for (const auto &[m, c] : entries)
                value += c * u_data[p][m];
              u_data[p][e] = value;
            }
        }
      if (!interface_known.empty())
        pcout << "Mixed Galerkin problem: " << interface_known.size()
              << " hanging nodes of the Neumann side on the interface, fixed "
                 "by the datum"
              << std::endl;
      // The flux of the Robin part in the data: g/b, and where the potential
      // is fixed by the Dirichlet datum the whole g/b - (a/b) u. The term
      // -(a/b) u of the unknowns is in the block operator.
      if (has_robin)
        {
          const std::vector<Vector<double>> known_flux =
            robin_product(u_data, [&](const types::global_dof_index e) {
              return role[e] == known_potential;
            });
          for (unsigned int p = 0; p < n_parts; ++p)
            {
              for (types::global_dof_index e = 0; e < n; ++e)
                if (robin[e])
                  g_data[p][e] = robin_datum[p][e] - known_flux[p][e];
              constraints.distribute(g_data[p]);
            }
        }

      // The operators of the whole surface, on rows and columns of all
      // indices, each process holding the rows of its degrees of freedom and
      // of their copies.
      IndexSet owned(n);
      owned.add_indices(this_cpu_set);
      for (types::global_dof_index e = n_original; e < n; ++e)
        if (this_cpu_set.is_element(original[e]))
          owned.add_index(e);
      owned.compress();
      // The dense single layer and its full pattern of the Dirichlet path are
      // not used here: freed before the three dense matrices of this
      // problem, and rebuilt by the next reinit().
      dirichlet_matrix.clear();
      full_sparsity_pattern.clear();
      // With Solution method = FMA the operators are applied by the fast
      // multipole method (GalerkinCalderonFMMOperator) instead of dense
      // matrices.
      const bool                      through_fmm   = solution_method == "FMA";
      TrilinosWrappers::SparseMatrix &single_layer  = mixed_single_layer,
                                     &double_layer  = mixed_double_layer,
                                     &hypersingular = mixed_hypersingular;
      // The Helmholtz kernel: the operators above of its real part, these of
      // its imaginary part, which couple the parts.
      const bool helmholtz = kernel_type == "helmholtz";
      AssertThrow(!helmholtz || n_parts == 2,
                  ExcMessage("The Helmholtz kernel needs a complex problem."));
      TrilinosWrappers::SparseMatrix &single_layer_imag =
                                       mixed_single_layer_imag,
                                     &double_layer_imag =
                                       mixed_double_layer_imag,
                                     &hypersingular_imag =
                                       mixed_hypersingular_imag;
      std::unique_ptr<GalerkinCalderonFMMOperator> &calderon = mixed_calderon;
      // Another component on the same mesh: the operators of the previous
      // one.
      const bool reuse =
        galerkin_reuse_operators && mixed_operators_size == n &&
        (through_fmm ? calderon != nullptr : single_layer.m() == n);
      if (reuse)
        pcout << "Mixed Galerkin problem: the operators of the previous "
                 "component"
              << std::endl;
      if (!through_fmm && !reuse)
        {
          const unsigned int n_matrices = helmholtz ? 6 : 3;
          pcout << "Mixed Galerkin problem: " << n_matrices
                << " dense matrices of " << n << " x " << n << ", about "
                << n_matrices * double(n) * double(n) * 16.0 / 1e9
                << " GB with the column indices" << std::endl;
          TrilinosWrappers::SparsityPattern full(owned, mpi_communicator);
          for (const auto e : owned)
            for (types::global_dof_index f = 0; f < n; ++f)
              full.add(e, f);
          full.compress();
          single_layer.reinit(full);
          double_layer.reinit(full);
          hypersingular.reinit(full);
          if (helmholtz)
            {
              single_layer_imag.reinit(full);
              double_layer_imag.reinit(full);
              hypersingular_imag.reinit(full);
            }
        }

      // The integrator, and with the Helmholtz kernel through the FMM a
      // second one of its imaginary part, with the same rules.
      const auto make_integrator = [&]() {
        auto result = std::make_unique<GalerkinPanelPairIntegrator<3>>(
          *mapping,
          *fe,
          galerkin_singular_quadrature == "iterated_duffy" ?
            GalerkinSingularQuadrature::iterated_duffy :
            GalerkinSingularQuadrature::sauter_schwab,
          galerkin_singular_quadrature_order,
          galerkin_duffy_outer_subdivisions,
          galerkin_near_singular_distance_ratio,
          galerkin_near_singular_maximum_depth,
          galerkin_near_singular_quadrature_order);
        result->set_far_field_tolerance(galerkin_far_field_tolerance);
        if (helmholtz)
          result->set_helmholtz(helmholtz_wavenumber, false);
        else
          result->set_screening(galerkin_screening());
        result->set_light_geometry(galerkin_light_geometry);
        result->set_folded_singular_order(
          galerkin_folded_singular_quadrature_order);
        result->set_material_singular_order(
          galerkin_singular_quadrature_material_ids,
          galerkin_material_singular_quadrature_order);
        result->set_singular_adaptation(galerkin_singular_adaptation,
                                        galerkin_singular_adaptation_ratio);
        result->set_skewed_singular_order(
          galerkin_skewed_singular_quadrature_order,
          galerkin_skewed_minimum_angle);
        result->set_kinked_singular_order(
          galerkin_kinked_singular_quadrature_order,
          galerkin_kinked_minimum_angle);
        result->set_kinked_distance_ratio(galerkin_kinked_distance_ratio);
        result->set_dof_index_map(
          [&](
            const typename DoFHandler<dim - 1, dim>::active_cell_iterator &cell,
            std::vector<types::global_dof_index> &indices) {
            indices = indices_of(cell);
          });
        return result;
      };
      const auto                      integrator_owner = make_integrator();
      GalerkinPanelPairIntegrator<3> &integrator       = *integrator_owner;
      std::unique_ptr<GalerkinPanelPairIntegrator<3>> integrator_imag;
      if (helmholtz && through_fmm)
        {
          integrator_imag = make_integrator();
          integrator_imag->set_helmholtz(helmholtz_wavenumber, true);
        }
      const auto assembly_start = std::chrono::steady_clock::now();
      const auto seconds_since  = [](const auto &since) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             since)
          .count();
      };
      if (!reuse && through_fmm)
        {
          GalerkinCalderonFMMOperator::AdditionalData data;
          data.quadrature_order = galerkin_quadrature_order;
          data.near_distance_ratio =
            std::max(galerkin_near_singular_distance_ratio,
                     galerkin_kinked_distance_ratio);
          data.fmm.order               = fmm_truncation_order();
          data.fmm.theta               = fma.opening_criterion();
          data.fmm.max_points_per_leaf = fma.points_per_leaf();
          data.dipole_order_increase   = fma.dipole_order_increase();
          data.preconditioner_order    = fma.preconditioner_order();
          data.preconditioner_theta    = fma.preconditioner_theta();
          data.preconditioner_points_per_leaf =
            fma.preconditioner_points_per_leaf();
          data.relaxed_order = fma.relaxed_order();
          data.relaxed_theta = fma.relaxed_theta();
          pcout << "Mixed Galerkin problem: V, K, K^T and W through the FMM, "
                   "order "
                << data.fmm.order << " (dipoles "
                << data.fmm.order + data.dipole_order_increase
                << "), opening criterion " << data.fmm.theta
                << ", quadrature order " << data.quadrature_order << std::endl;
          calderon =
            std::make_unique<GalerkinCalderonFMMOperator>(mpi_communicator);
          // The near-field blocks of the previous mesh, for adaptive
          // refinement, if the element, the mapping and the rules are the
          // same.
          if (reuse_near_field)
            {
              const std::vector<double> signature = {
                double(fe->degree),
                double(exact_geometry ? geometry_degree_in_use :
                                        mapping_degree),
                double(data.quadrature_order),
                double(galerkin_singular_quadrature_order),
                double(galerkin_folded_singular_quadrature_order),
                double(galerkin_skewed_singular_quadrature_order),
                galerkin_skewed_minimum_angle,
                double(galerkin_kinked_singular_quadrature_order),
                galerkin_kinked_minimum_angle,
                galerkin_kinked_distance_ratio,
                double(galerkin_material_singular_quadrature_order),
                data.near_distance_ratio,
                galerkin_singular_adaptation ?
                  galerkin_singular_adaptation_ratio :
                  0.};
              if (signature != near_field_signature)
                {
                  near_field_cache.blocks.clear();
                  near_field_signature = signature;
                }
            }
          calderon->reinit(dh,
                           *mapping,
                           cell_indices,
                           n,
                           constraints,
                           integrator,
                           data,
                           reuse_near_field ? &near_field_cache : nullptr,
                           integrator_imag.get());
          pcout << "Mixed Galerkin problem: FMM set up in "
                << seconds_since(assembly_start) << " s" << std::endl;
          calderon->print_statistics(pcout.get_stream());
        }
      else if (!reuse)
        {
          integrator.assemble_single_double_hypersingular(
            dh,
            constraints,
            single_layer,
            double_layer,
            hypersingular,
            galerkin_quadrature_order,
            this_mpi_process);
          single_layer.compress(VectorOperation::add);
          double_layer.compress(VectorOperation::add);
          hypersingular.compress(VectorOperation::add);
          if (helmholtz)
            {
              // The imaginary part sin(k r) / (4 pi r), with the same rules.
              integrator.set_helmholtz(helmholtz_wavenumber, true);
              integrator.assemble_single_double_hypersingular(
                dh,
                constraints,
                single_layer_imag,
                double_layer_imag,
                hypersingular_imag,
                galerkin_quadrature_order,
                this_mpi_process);
              integrator.set_helmholtz(helmholtz_wavenumber, false);
              single_layer_imag.compress(VectorOperation::add);
              double_layer_imag.compress(VectorOperation::add);
              hypersingular_imag.compress(VectorOperation::add);
            }
        }
      mixed_operators_size = n;
      if (!through_fmm && !reuse)
        {
          const auto &profile = integrator.rhs_profile();
          pcout << "Mixed Galerkin problem: V, K and W assembled in "
                << seconds_since(assembly_start)
                << " s; on the slowest process far pairs "
                << Utilities::MPI::max(profile.far_seconds, mpi_communicator)
                << " s, near and singular pairs "
                << Utilities::MPI::max(profile.near_seconds, mpi_communicator)
                << " s" << std::endl
                << "  rule construction "
                << Utilities::MPI::max(profile.setup_seconds, mpi_communicator)
                << " s, of which geometry "
                << Utilities::MPI::max(profile.geometry_seconds,
                                       mpi_communicator)
                << " s and shape values "
                << Utilities::MPI::max(profile.shape_seconds, mpi_communicator)
                << " s; kernel loops "
                << Utilities::MPI::max(profile.kernel_seconds, mpi_communicator)
                << " s; "
                << Utilities::MPI::sum(double(profile.singular_leaves),
                                       mpi_communicator)
                << " singular leaves ("
                << Utilities::MPI::sum(double(profile.singular_points),
                                       mpi_communicator)
                << " points), "
                << Utilities::MPI::sum(double(profile.regular_leaves),
                                       mpi_communicator)
                << " regular leaves" << std::endl;
        }

      // Products of the distributed matrices with vectors that every process
      // holds whole.
      TrilinosWrappers::MPI::Vector in(owned, mpi_communicator),
        out(owned, mpi_communicator);
      using CalderonOperator = GalerkinCalderonFMMOperator::Operator;
      const auto product     = [&](const TrilinosWrappers::SparseMatrix &matrix,
                               const Vector<double>                 &x,
                               const bool transpose) {
        if (through_fmm)
          {
            const CalderonOperator op =
              &matrix == &single_layer  ? CalderonOperator::single_layer :
                  &matrix == &hypersingular ? CalderonOperator::hypersingular :
                  transpose ? CalderonOperator::double_layer_transpose :
                              CalderonOperator::double_layer;
            Vector<double> y(n);
            calderon->vmult(op, y, x);
            return y;
          }
        for (const auto e : owned)
          in[e] = x[e];
        in.compress(VectorOperation::insert);
        if (transpose)
          matrix.Tvmult(out, in);
        else
          matrix.vmult(out, in);
        return Vector<double>(out);
      };

      // The sign of K in the convention of the Calderon identities, with the
      // normals out of the domain: (1/2 I + K) 1 = 0.
      Vector<double> ones(n), mass_ones(n);
      ones = 1.0;
      mass.vmult(mass_ones, ones);
      const Vector<double> double_layer_ones =
        product(double_layer, ones, false);
      Vector<double> plus(mass_ones), minus(mass_ones);
      plus *= 0.5;
      minus *= 0.5;
      plus += double_layer_ones;
      minus -= double_layer_ones;
      // The rows of hanging nodes hold only the diagonal of the condensed
      // matrices.
      for (types::global_dof_index i = 0; i < n; ++i)
        if (role[i] == hanging)
          plus[i] = minus[i] = mass_ones[i] = 0;
      // The identity holds for the Laplace kernel, and nearly for small
      // kappa or k; for the Helmholtz kernel, whose double layer on the
      // constants departs from it as k grows, the sign follows from the
      // orientation of the normals instead: out of the enclosed volume,
      // (1/3) int x.n > 0, as the identity gives for the Laplace kernel.
      double volume = 0;
      for (const auto &cell : dh.active_cell_iterators())
        {
          values.reinit(cell);
          for (unsigned int q = 0; q < quadrature.size(); ++q)
            volume += values.quadrature_point(q) * values.normal_vector(q) *
                      values.JxW(q) / 3.0;
        }
      const double k_sign = helmholtz ?
                              (volume > 0 ? 1.0 : -1.0) :
                              (plus.l2_norm() < minus.l2_norm() ? 1.0 : -1.0);
      if (!helmholtz && (volume > 0) != (k_sign > 0))
        pcout << "Mixed Galerkin problem: the identity and the orientation of "
                 "the normals disagree on the sign of K (volume "
              << volume << ")" << std::endl;
      // PIBEM_MIXED_DIAGNOSTICS: the checks that cost products, |W 1|, the
      // residual of the exact solution and the error of the relaxed
      // products.
      const bool diagnostics =
        std::getenv("PIBEM_MIXED_DIAGNOSTICS") != nullptr;
      pcout << "Mixed Galerkin problem: |(1/2 M + K) 1| / |1/2 M 1| = "
            << plus.l2_norm() / (0.5 * mass_ones.l2_norm())
            << ", with K of the opposite sign "
            << minus.l2_norm() / (0.5 * mass_ones.l2_norm())
            << "; enclosed volume " << volume;
      if (diagnostics)
        pcout << "; |W 1| = " << product(hypersingular, ones, false).l2_norm();
      pcout << std::endl;

      // The block operator on vectors of all degrees of freedom: rows and
      // columns of the flux unknowns, of the free potentials, whose rows
      // collect those of their tied copies, and the identity elsewhere.
      const auto split =
        [&](const Vector<double> &x, Vector<double> &t, Vector<double> &u) {
          t.reinit(n);
          u.reinit(n);
          for (types::global_dof_index i = 0; i < n; ++i)
            if (role[i] == flux)
              t[i] = x[i];
            else if (role[i] == free_potential || role[i] == tied_potential)
              u[i] = x[master[i]];
        };
      const auto combine = [&](const Vector<double> &dirichlet_rows,
                               const Vector<double> &neumann_rows,
                               const Vector<double> &identity,
                               Vector<double>       &y) {
        y.reinit(n);
        for (types::global_dof_index i = 0; i < n; ++i)
          if (role[i] == flux)
            y[i] = dirichlet_rows[i];
          else if (role[i] == free_potential || role[i] == tied_potential)
            y[master[i]] += neumann_rows[i];
        for (types::global_dof_index i = 0; i < n; ++i)
          if (role[i] == tied_potential || role[i] == known_potential ||
              role[i] == hanging)
            y[i] = identity[i];
      };
      struct BlockOperator
      {
        std::function<void(Vector<double> &, const Vector<double> &)> apply;
        void
        vmult(Vector<double> &y, const Vector<double> &x) const
        {
          apply(y, x);
        }
      } block;
      // With relaxed_rows, the products of the FMM through the coarser
      // expansions of the preconditioner (the last steps of GMRES).
      bool relaxed_rows = false;
      // The vector of one part in the vector of all parts.
      const auto part = [&](const Vector<double> &x, const unsigned int p) {
        Vector<double> v(n);
        std::copy(x.begin() + p * n, x.begin() + (p + 1) * n, v.begin());
        return v;
      };
      const auto set_part =
        [&](Vector<double> &x, const unsigned int p, const Vector<double> &v) {
          std::copy(v.begin(), v.end(), x.begin() + p * n);
        };
      // On the Robin part the flux -(a/b) u of the unknowns joins the flux
      // of the Dirichlet part in V and K^T, and its identity term 1/2 M
      // goes to the potential rows. The operators act on each part.
      block.apply = [&](Vector<double> &y, const Vector<double> &x) {
        y.reinit(n_parts * n);
        std::vector<Vector<double>> t(n_parts), u(n_parts), r;
        for (unsigned int p = 0; p < n_parts; ++p)
          split(part(x, p), t[p], u[p]);
        if (has_robin)
          {
            r = robin_product(u, [&](const types::global_dof_index e) {
              return role[e] == free_potential || role[e] == tied_potential;
            });
            for (unsigned int p = 0; p < n_parts; ++p)
              t[p] -= r[p];
          }
        // The Helmholtz kernel through the FMM: the complex rows of both
        // parts at once.
        std::array<Vector<double>, 2> complex_dirichlet, complex_neumann;
        if (through_fmm && helmholtz)
          calderon->vmult_rows_complex(t[0],
                                       t[1],
                                       u[0],
                                       u[1],
                                       k_sign,
                                       complex_dirichlet[0],
                                       complex_dirichlet[1],
                                       complex_neumann[0],
                                       complex_neumann[1],
                                       relaxed_rows);
        for (unsigned int p = 0; p < n_parts; ++p)
          {
            Vector<double> dirichlet_rows, neumann_rows, rows;
            if (through_fmm && helmholtz)
              {
                dirichlet_rows = complex_dirichlet[p];
                neumann_rows   = complex_neumann[p];
              }
            else if (through_fmm)
              calderon->vmult_rows(
                t[p], u[p], k_sign, dirichlet_rows, neumann_rows, relaxed_rows);
            else
              {
                dirichlet_rows = product(single_layer, t[p], false);
                dirichlet_rows.add(-k_sign, product(double_layer, u[p], false));
                neumann_rows = product(hypersingular, u[p], false);
                neumann_rows.add(k_sign, product(double_layer, t[p], true));
                if (helmholtz)
                  {
                    // The imaginary parts of the operators on the other part:
                    // (A_r + i A_i)(x_0 + i x_1), with -A_i x_1 in the real
                    // rows and A_i x_0 in the imaginary ones.
                    const unsigned int q    = 1 - p;
                    const double       sign = p == 0 ? -1.0 : 1.0;
                    dirichlet_rows.add(sign,
                                       product(single_layer_imag, t[q], false));
                    dirichlet_rows.add(-sign * k_sign,
                                       product(double_layer_imag, u[q], false));
                    neumann_rows.add(sign,
                                     product(hypersingular_imag, u[q], false));
                    neumann_rows.add(sign * k_sign,
                                     product(double_layer_imag, t[q], true));
                  }
              }
            if (has_robin)
              {
                Vector<double> mass_r(n);
                mass.vmult(mass_r, r[p]);
                neumann_rows.add(0.5, mass_r);
              }
            combine(dirichlet_rows, neumann_rows, part(x, p), rows);
            set_part(y, p, rows);
          }
      };

      // The right-hand side: 1/2 M u + k K u - V g on the flux rows and
      // 1/2 M g - k K^T g - W u on the potential rows, the mass terms minus
      // the rows of the operator at (g, u), through the FMM in one product.
      Vector<double>                rhs(n_parts * n);
      std::array<Vector<double>, 2> complex_dirichlet, complex_neumann;
      if (through_fmm && helmholtz)
        calderon->vmult_rows_complex(g_data[0],
                                     g_data[1],
                                     u_data[0],
                                     u_data[1],
                                     k_sign,
                                     complex_dirichlet[0],
                                     complex_dirichlet[1],
                                     complex_neumann[0],
                                     complex_neumann[1]);
      for (unsigned int p = 0; p < n_parts; ++p)
        {
          Vector<double> dirichlet_rows(n), neumann_rows(n), zero(n), rows;
          mass.vmult(dirichlet_rows, u_data[p]);
          dirichlet_rows *= 0.5;
          mass.vmult(neumann_rows, g_data[p]);
          neumann_rows *= 0.5;
          if (through_fmm && helmholtz)
            {
              dirichlet_rows -= complex_dirichlet[p];
              neumann_rows -= complex_neumann[p];
            }
          else if (through_fmm)
            {
              Vector<double> operator_dirichlet, operator_neumann;
              calderon->vmult_rows(g_data[p],
                                   u_data[p],
                                   k_sign,
                                   operator_dirichlet,
                                   operator_neumann);
              dirichlet_rows -= operator_dirichlet;
              neumann_rows -= operator_neumann;
            }
          else
            {
              dirichlet_rows.add(k_sign,
                                 product(double_layer, u_data[p], false));
              dirichlet_rows.add(-1.0, product(single_layer, g_data[p], false));
              neumann_rows.add(-k_sign, product(double_layer, g_data[p], true));
              neumann_rows.add(-1.0, product(hypersingular, u_data[p], false));
              if (helmholtz)
                {
                  const unsigned int q    = 1 - p;
                  const double       sign = p == 0 ? -1.0 : 1.0;
                  dirichlet_rows.add(sign * k_sign,
                                     product(double_layer_imag,
                                             u_data[q],
                                             false));
                  dirichlet_rows.add(
                    -sign, product(single_layer_imag, g_data[q], false));
                  neumann_rows.add(-sign * k_sign,
                                   product(double_layer_imag, g_data[q], true));
                  neumann_rows.add(
                    -sign, product(hypersingular_imag, u_data[q], false));
                }
            }
          combine(dirichlet_rows, neumann_rows, zero, rows);
          set_part(rhs, p, rows);
        }

      // Diagonal preconditioner; for two parts the diagonal is complex on
      // the Robin part, w + 1/2 (a/b) m, and its inverse couples the parts.
      Vector<double> diagonal(n), diagonal_imag(n);
      {
        Vector<double> v_diagonal(n), w_diagonal(n);
        if (through_fmm)
          {
            v_diagonal = calderon->diagonal(CalderonOperator::single_layer);
            w_diagonal = calderon->diagonal(CalderonOperator::hypersingular);
          }
        else
          {
            TrilinosWrappers::MPI::Vector v_local(owned, mpi_communicator),
              w_local(owned, mpi_communicator);
            for (const auto e : owned)
              {
                v_local[e] = single_layer.diag_element(e);
                w_local[e] = hypersingular.diag_element(e);
              }
            v_local.compress(VectorOperation::insert);
            w_local.compress(VectorOperation::insert);
            v_diagonal = Vector<double>(v_local);
            w_diagonal = Vector<double>(w_local);
          }
        // The Helmholtz kernel: the diagonals of the imaginary parts too.
        Vector<double> v_diagonal_imag(n), w_diagonal_imag(n);
        if (helmholtz)
          {
            TrilinosWrappers::MPI::Vector v_local(owned, mpi_communicator),
              w_local(owned, mpi_communicator);
            for (const auto e : owned)
              {
                v_local[e] = single_layer_imag.diag_element(e);
                w_local[e] = hypersingular_imag.diag_element(e);
              }
            v_local.compress(VectorOperation::insert);
            w_local.compress(VectorOperation::insert);
            v_diagonal_imag = Vector<double>(v_local);
            w_diagonal_imag = Vector<double>(w_local);
          }
        for (types::global_dof_index i = 0; i < n; ++i)
          if (role[i] == flux)
            {
              diagonal[i]      = v_diagonal[i];
              diagonal_imag[i] = v_diagonal_imag[i];
            }
          else if (role[i] == free_potential || role[i] == tied_potential)
            {
              diagonal[master[i]] +=
                w_diagonal[i] +
                (robin[i] ? 0.5 * robin_coefficient[i] * mass.diag_element(i) :
                            0.0);
              diagonal_imag[master[i]] += w_diagonal_imag[i];
              if (robin[i])
                diagonal_imag[master[i]] +=
                  0.5 * robin_coefficient_imag[i] * mass.diag_element(i);
            }
        for (types::global_dof_index i = 0; i < n; ++i)
          if (role[i] == tied_potential || role[i] == known_potential ||
              role[i] == hanging)
            {
              diagonal[i]      = 1.0;
              diagonal_imag[i] = 0.0;
            }
      }

      // The consistency of the discrete system: the residual of the exact
      // solution, the flux projected in L2 on the Dirichlet part and the
      // potential interpolated on the Neumann part.
      if (diagnostics || std::getenv("PIBEM_RESIDUAL_DUMP") != nullptr)
        {
          Vector<double> exact(n_parts * n);
          for (unsigned int p = 0; p < n_parts; ++p)
            {
              Vector<double> exact_part = project_flux(true, nullptr, p);
              for (types::global_dof_index e = 0; e < n; ++e)
                if (role[e] == free_potential)
                  exact_part[e] = potential_at[p][e]->value(point(e));
                else if (role[e] != flux)
                  exact_part[e] = 0;
              set_part(exact, p, exact_part);
            }
          Vector<double> residual;
          block.vmult(residual, exact);
          residual -= rhs;
          // PIBEM_RESIDUAL_DUMP=file: for every flux and free potential
          // unknown, its support point, whether it is a flux, its residual and
          // its right-hand side; the imaginary part after the real one.
          if (const char *name = std::getenv("PIBEM_RESIDUAL_DUMP");
              name != nullptr && this_mpi_process == 0)
            {
              std::ofstream out(name);
              out << std::setprecision(10);
              for (types::global_dof_index i = 0; i < n_parts * n; ++i)
                {
                  const types::global_dof_index e = i % n;
                  if (role[e] == flux || role[e] == free_potential)
                    out << point(e) << ' ' << (role[e] == flux) << ' '
                        << residual[i] << ' ' << rhs[i] << '\n';
                }
            }
          pcout << "Mixed Galerkin problem: relative residual of the exact "
                   "solution "
                << residual.l2_norm() / rhs.l2_norm() << std::endl;
        }

      // GMRES, every process running the same iteration on whole vectors.
      // The flux and the potential rows have different scales, about h^3
      // and h: the residual is reduced relative to its preconditioned start.
      Vector<double> x(n_parts * n);
      // On a refined mesh, start from the traces of the previous one: each
      // cell takes the polynomial of its ancestor among the cells of that
      // mesh, at its support points mapped into the reference cell of the
      // ancestor; the values of all parts, one after the other.
      if (reuse_near_field && !transfer_values.empty() &&
          transfer_degree == fe->degree &&
          transfer_values.begin()->second.size() == n_parts * fe->dofs_per_cell)
        {
          const auto  &unit_points = fe->get_unit_support_points();
          unsigned int transferred = 0;
          for (const auto &cell : dh.active_cell_iterators())
            {
              const auto &cell_dofs = indices_of(cell);
              for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                {
                  const types::global_dof_index e        = cell_dofs[i];
                  const bool                    flux_dof = role[e] == flux;
                  const bool                    potential_dof =
                    role[e] == free_potential || role[e] == tied_potential;
                  if (!flux_dof && !potential_dof)
                    continue;
                  Point<dim - 1> point    = unit_points[i];
                  auto           ancestor = cell;
                  auto           found    = transfer_values.find(
                    {{ancestor->level(), ancestor->index()}});
                  while (found == transfer_values.end() &&
                         ancestor->level() > 0)
                    {
                      const auto   parent = ancestor->parent();
                      unsigned int child  = 0;
                      for (unsigned int k = 0; k < parent->n_children(); ++k)
                        if (parent->child(k) == ancestor)
                          child = k;
                      point = GeometryInfo<dim - 1>::child_to_cell_coordinates(
                        point, child, parent->refinement_case());
                      ancestor = parent;
                      found    = transfer_values.find(
                        {{ancestor->level(), ancestor->index()}});
                    }
                  if (found == transfer_values.end())
                    continue;
                  for (unsigned int p = 0; p < n_parts; ++p)
                    {
                      double value = 0;
                      for (unsigned int j = 0; j < fe->dofs_per_cell; ++j)
                        value += found->second[p * fe->dofs_per_cell + j] *
                                 fe->shape_value(j, point);
                      x[p * n + (flux_dof ? e : master[e])] = value;
                    }
                  ++transferred;
                }
            }
          pcout << "Mixed Galerkin problem: initial guess from the previous "
                   "mesh at "
                << transferred << " cell nodes" << std::endl;
        }
      // GMRES stops when the preconditioned residual falls below the given
      // fraction of the preconditioned right-hand side: from zero, its
      // reduction relative to the start.
      CollectiveControl<SolverControl> control(
        mpi_communicator, std::max(solver_control.max_steps(), 5000u), 1e-300);
      const auto set_tolerance = [&](const auto &preconditioner) {
        Vector<double> preconditioned_rhs(n_parts * n);
        preconditioner.vmult(preconditioned_rhs, rhs);
        control.set_tolerance(
          mixed_galerkin_solver_reduction *
          Utilities::MPI::broadcast(mpi_communicator,
                                    preconditioned_rhs.l2_norm()));
      };
      SolverGMRES<Vector<double>> gmres(
        control, SolverGMRES<Vector<double>>::AdditionalData(400));
      unsigned int gmres_steps = 0;
      // For two parts the inverse of the complex diagonal, its real and
      // imaginary part.
      struct Diagonal
      {
        Vector<double> inverse, inverse_imag;
        void
        vmult(Vector<double> &y, const Vector<double> &x) const
        {
          y = x;
          if (inverse_imag.size() == 0)
            {
              y.scale(inverse);
              return;
            }
          const types::global_dof_index n = inverse.size();
          for (types::global_dof_index i = 0; i < n; ++i)
            {
              y[i]     = inverse[i] * x[i] - inverse_imag[i] * x[n + i];
              y[n + i] = inverse[i] * x[n + i] + inverse_imag[i] * x[i];
            }
        }
      } preconditioner;
      preconditioner.inverse.reinit(n);
      if (n_parts == 1)
        for (types::global_dof_index i = 0; i < n; ++i)
          preconditioner.inverse[i] =
            diagonal[i] != 0.0 ? 1.0 / diagonal[i] : 1.0;
      else
        {
          preconditioner.inverse_imag.reinit(n);
          for (types::global_dof_index i = 0; i < n; ++i)
            {
              const double a = diagonal[i], b = diagonal_imag[i],
                           s                 = a * a + b * b;
              preconditioner.inverse[i]      = s != 0.0 ? a / s : 1.0;
              preconditioner.inverse_imag[i] = s != 0.0 ? -b / s : 0.0;
            }
        }
      if (linear_solver == "LU")
        {
          AssertThrow(n_parts == 2 && !through_fmm,
                      ExcMessage("Linear solver = LU: a complex problem with "
                                 "Solution method = Direct."));
          // The complex matrix of the block operator, factorized once for
          // the components with the same coefficients of the Robin part.
          std::vector<double> data(2 * n), layout(2 * n);
          for (types::global_dof_index e = 0; e < n; ++e)
            {
              data[2 * e]       = robin[e] ? robin_coefficient[e] : 0.0;
              data[2 * e + 1]   = robin[e] ? robin_coefficient_imag[e] : 0.0;
              layout[2 * e]     = role[e];
              layout[2 * e + 1] = master[e];
            }
          data.insert(data.end(), layout.begin(), layout.end());
          if (reuse && dense_lu.is_factorized() && data == dense_lu_data)
            pcout << "Dense LU: the factors of the previous solve" << std::endl;
          else
            {
              // 0 the flux unknowns, 1 the potentials, 2 the identity rows.
              std::vector<char> kind(n, 2);
              for (types::global_dof_index e = 0; e < n; ++e)
                if (role[e] == flux)
                  kind[e] = 0;
                else if (role[e] == free_potential || role[e] == tied_potential)
                  kind[e] = 1;
              factorize_mixed_system(kind,
                                     master,
                                     robin,
                                     robin_coefficient,
                                     robin_coefficient_imag,
                                     mass,
                                     owned,
                                     k_sign);
              dense_lu_data = data;
            }

          // Flexible GMRES on the rows scaled by the diagonal, as its other
          // preconditioners stop on them, with the factors as the
          // preconditioner, which recover the digits of single precision.
          struct ScaledOperator
          {
            const BlockOperator &block;
            const Diagonal      &scaling;
            void
            vmult(Vector<double> &y, const Vector<double> &x) const
            {
              Vector<double> rows;
              block.vmult(rows, x);
              scaling.vmult(y, rows);
            }
          } scaled{block, preconditioner};
          struct ScaledFactors
          {
            const DenseComplexLU &factors;
            const Diagonal       &scaling;
            void
            vmult(Vector<double> &y, const Vector<double> &x) const
            {
              const types::global_dof_index     n = scaling.inverse.size();
              std::vector<std::complex<double>> values(n);
              for (types::global_dof_index i = 0; i < n; ++i)
                values[i] = std::complex<double>(x[i], x[n + i]) /
                            std::complex<double>(scaling.inverse[i],
                                                 scaling.inverse_imag[i]);
              factors.solve(values);
              y.reinit(2 * n, true);
              for (types::global_dof_index i = 0; i < n; ++i)
                {
                  y[i]     = values[i].real();
                  y[n + i] = values[i].imag();
                }
            }
          } factors{dense_lu, preconditioner};
          Vector<double> scaled_rhs;
          preconditioner.vmult(scaled_rhs, rhs);
          set_tolerance(preconditioner);
          // Correct the solution with a few steps on its true residual, until
          // this meets the tolerance or stops falling: on large matrices
          // rounding keeps it above the tolerance.
          const double rhs_norm =
            Utilities::MPI::broadcast(mpi_communicator, scaled_rhs.l2_norm());
          double         norm = rhs_norm;
          Vector<double> residual(scaled_rhs), correction(n_parts * n), y;
          x = 0;
          for (unsigned int cycle = 0; cycle < 10 && norm > control.tolerance();
               ++cycle)
            {
              CollectiveControl<IterationNumberControl> steps(
                mpi_communicator, 5, 0.5 * control.tolerance());
              SolverFGMRES<Vector<double>> flexible(steps);
              correction = 0;
              flexible.solve(scaled, correction, residual, factors);
              gmres_steps += steps.last_step();
              correction += x;
              scaled.vmult(y, correction);
              residual = scaled_rhs;
              residual -= y;
              const double previous = norm;
              norm =
                Utilities::MPI::broadcast(mpi_communicator, residual.l2_norm());
              if (norm >= previous)
                {
                  norm = previous;
                  break;
                }
              x = correction;
              if (norm > 0.1 * previous)
                break;
            }
          AssertThrow(norm <= 1e-8 * rhs_norm,
                      ExcMessage("The factors of the dense LU leave a "
                                 "relative residual of " +
                                 std::to_string(norm / rhs_norm) +
                                 "; set Dense LU precision = double."));
          pcout << "Dense LU: relative residual " << norm / rhs_norm
                << std::endl;
        }
      else if (mixed_galerkin_preconditioner == "calderon")
        {
          // The Calderon preconditioner (MixedCalderonPreconditioner), with
          // a rank-one term for each piece of the Dirichlet part: its flux
          // unknowns joined through the cells.
          std::vector<types::global_dof_index> piece_of(n);
          for (types::global_dof_index e = 0; e < n; ++e)
            piece_of[e] = e;
          const auto find = [&](types::global_dof_index e) {
            while (piece_of[e] != e)
              e = piece_of[e] = piece_of[piece_of[e]];
            return e;
          };
          for (const auto &cell : dh.active_cell_iterators())
            if (is_dirichlet_cell(cell))
              {
                types::global_dof_index first = numbers::invalid_dof_index;
                for (const auto e : indices_of(cell))
                  if (role[e] == flux)
                    {
                      if (first == numbers::invalid_dof_index)
                        first = find(e);
                      else
                        piece_of[find(e)] = first;
                    }
              }
          std::map<types::global_dof_index, unsigned int> piece_number;
          std::vector<unsigned int> piece(n, numbers::invalid_unsigned_int);
          std::vector<MixedCalderonPreconditioner::Kind> kind(
            n, MixedCalderonPreconditioner::other);
          for (types::global_dof_index e = 0; e < n; ++e)
            if (role[e] == flux)
              {
                kind[e] = MixedCalderonPreconditioner::flux;
                piece[e] =
                  piece_number.try_emplace(find(e), piece_number.size())
                    .first->second;
              }
            else if (role[e] == free_potential)
              kind[e] = MixedCalderonPreconditioner::free_potential;
            else if (role[e] == tied_potential)
              kind[e] = MixedCalderonPreconditioner::tied_potential;
          // PIBEM_CALDERON_LUMPED: the lumped masses.
          const MixedCalderonPreconditioner calderon_preconditioner(
            kind,
            master,
            piece,
            mass,
            [&](const Vector<double> &v) {
              return product(single_layer, v, false);
            },
            [&](const Vector<double> &v_src,
                const Vector<double> &w_src,
                Vector<double>       &v,
                Vector<double>       &w) {
              if (through_fmm)
                calderon->vmult_preconditioner_pair(v_src, w_src, v, w);
              else
                {
                  v = product(single_layer, v_src, false);
                  w = product(hypersingular, w_src, false);
                }
            },
            std::getenv("PIBEM_CALDERON_LUMPED") != nullptr);
          // For two parts, on each part: the coupling of the parts on the
          // Robin part is not in it.
          struct PerPart
          {
            const MixedCalderonPreconditioner &preconditioner;
            const types::global_dof_index      n;
            void
            vmult(Vector<double> &y, const Vector<double> &x) const
            {
              if (x.size() == n)
                {
                  preconditioner.vmult(y, x);
                  return;
                }
              y.reinit(x.size());
              Vector<double> x_part(n), y_part(n);
              for (types::global_dof_index offset = 0; offset < x.size();
                   offset += n)
                {
                  std::copy(x.begin() + offset,
                            x.begin() + offset + n,
                            x_part.begin());
                  preconditioner.vmult(y_part, x_part);
                  std::copy(y_part.begin(), y_part.end(), y.begin() + offset);
                }
            }
          } calderon_parts{calderon_preconditioner, n};
          if (calderon_preconditioner.n_pieces() > 1)
            pcout << "Mixed Galerkin problem: the Dirichlet part in "
                  << calderon_preconditioner.n_pieces() << " pieces"
                  << std::endl;
          pcout << "Mixed Galerkin problem: Calderon preconditioner"
                << std::endl;
          set_tolerance(calderon_parts);
          if (through_fmm && mixed_galerkin_relaxation > 0.)
            {
              // Inexact GMRES (Simoncini and Szyld, Bouras and Fraysse): a
              // product may err by about the tolerance over the residual
              // reached, relative to the start, so the steps after the
              // residual has fallen below the given fraction of the
              // preconditioned right-hand side use the relaxed products;
              // the fraction should be about the reduction over the error
              // of those products, which PIBEM_MIXED_DIAGNOSTICS measures.
              Vector<double> preconditioned_rhs(n_parts * n);
              calderon_parts.vmult(preconditioned_rhs, rhs);
              const double rhs_norm = preconditioned_rhs.l2_norm();
              if (diagnostics)
                {
                  Vector<double> probe(n_parts * n), full, coarse;
                  for (types::global_dof_index i = 0; i < n_parts * n; ++i)
                    if (role[i % n] == flux || role[i % n] == free_potential)
                      probe[i] = std::sin(1.0 + 7.3 * i) + 0.5;
                  block.vmult(full, probe);
                  relaxed_rows = true;
                  block.vmult(coarse, probe);
                  relaxed_rows = false;
                  coarse -= full;
                  pcout << "Mixed Galerkin problem: relaxed products below "
                        << mixed_galerkin_relaxation
                        << " of the right-hand side, relative error "
                        << coarse.l2_norm() / full.l2_norm() << std::endl;
                }
              unsigned int relaxed_steps = 0;
              const auto   apply         = [&](Vector<double>       &y,
                                     const Vector<double> &v,
                                     const double          residual) {
                relaxed_rows = residual < mixed_galerkin_relaxation * rhs_norm;
                relaxed_steps += relaxed_rows;
                Vector<double> w(n_parts * n);
                block.vmult(w, v);
                relaxed_rows = false;
                calderon_parts.vmult(y, w);
              };
              gmres_steps = InexactGMRES::solve(apply,
                                                preconditioned_rhs,
                                                x,
                                                control.tolerance(),
                                                control.max_steps());
              pcout << "Mixed Galerkin problem: " << relaxed_steps << " of "
                    << gmres_steps << " steps with relaxed products"
                    << std::endl;
            }
          else
            {
              gmres.solve(block, x, rhs, calderon_parts);
              gmres_steps = control.last_step();
            }
          pcout << "Mixed Galerkin problem: "
                << calderon_preconditioner.n_applications()
                << " applications of the preconditioner in "
                << calderon_preconditioner.seconds() << " s, of which "
                << calderon_preconditioner.mass_seconds()
                << " s in the mass solves (process 0)" << std::endl;
        }
      else
        {
          set_tolerance(preconditioner);
          gmres.solve(block, x, rhs, preconditioner);
          gmres_steps = control.last_step();
        }
      {
        // The true residual, block by block.
        Vector<double> residual;
        block.vmult(residual, x);
        residual -= rhs;
        double r[2] = {0, 0}, f[2] = {0, 0};
        for (types::global_dof_index i = 0; i < n_parts * n; ++i)
          if (role[i % n] == flux || role[i % n] == free_potential)
            {
              const unsigned int b = role[i % n] == flux ? 0 : 1;
              r[b] += residual[i] * residual[i];
              f[b] += rhs[i] * rhs[i];
            }
        pcout << "Mixed Galerkin problem: relative residual of the flux rows "
              << std::sqrt(r[0] / f[0]) << ", of the potential rows "
              << std::sqrt(r[1] / f[1]) << std::endl;
      }
      pcout << "Mixed Galerkin problem: GMRES iterations: " << gmres_steps
            << ", in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             start)
                 .count()
            << " s since the start of the mixed solve" << std::endl;
      if (calderon)
        calderon->print_statistics(pcout.get_stream());

      // The traces on the whole surface: the potentials first, from which
      // the flux of the Robin part follows.
      std::vector<Vector<double>> u_full(n_parts, Vector<double>(n)),
        t_full(n_parts, Vector<double>(n));
      for (unsigned int p = 0; p < n_parts; ++p)
        for (types::global_dof_index i = 0; i < n; ++i)
          switch (role[i])
            {
              case flux:
              case known_potential:
                u_full[p][i] = u_data[p][i];
                break;
              case free_potential:
              case tied_potential:
                u_full[p][i] = x[p * n + master[i]];
                break;
              case hanging:
                break;
            }
      const std::vector<Vector<double>> unknown_robin_flux =
        robin_product(u_full, [&](const types::global_dof_index e) {
          return role[e] == free_potential || role[e] == tied_potential;
        });
      for (unsigned int p = 0; p < n_parts; ++p)
        {
          for (types::global_dof_index i = 0; i < n; ++i)
            switch (role[i])
              {
                case flux:
                  t_full[p][i] = x[p * n + i];
                  break;
                case free_potential:
                case tied_potential:
                  t_full[p][i] = g_data[p][i] - unknown_robin_flux[p][i];
                  break;
                case known_potential:
                  t_full[p][i] = g_data[p][i];
                  break;
                case hanging:
                  break;
              }
          constraints.distribute(u_full[p]);
          constraints.distribute(t_full[p]);
        }
      // The traces on the cells, for the next solve on a refined mesh.
      if (reuse_near_field)
        {
          transfer_values.clear();
          transfer_degree = fe->degree;
          for (const auto &cell : dh.active_cell_iterators())
            {
              const auto         &cell_dofs = indices_of(cell);
              std::vector<double> local(n_parts * fe->dofs_per_cell);
              const bool          d = is_dirichlet_cell(cell);
              for (unsigned int p = 0; p < n_parts; ++p)
                for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                  local[p * fe->dofs_per_cell + i] =
                    (d ? t_full : u_full)[p][cell_dofs[i]];
              transfer_values[{{cell->level(), cell->index()}}] =
                std::move(local);
            }
        }
      // At degrees of freedom of both parts, the Dirichlet side; the mean of
      // the flux of the copies of a side at sharp edges.
      for (unsigned int p = 0; p < n_parts; ++p)
        {
          for (const auto i : this_cpu_set)
            {
              (*phi[p])[i] = u_full[p][i];

              double       sum      = 0;
              unsigned int n_copies = 0;
              for (const auto e : indices_at[i])
                if (on_dirichlet[e] == on_dirichlet[i])
                  {
                    sum += t_full[p][e];
                    ++n_copies;
                  }
              (*dphi_dn[p])[i] = sum / n_copies;
            }
          phi[p]->compress(VectorOperation::insert);
          dphi_dn[p]->compress(VectorOperation::insert);
        }

      // Error indicators for adaptive refinement: on each cell the jumps of
      // the conormal derivative of the discrete trace, the flux on the
      // Dirichlet part and the potential on the Neumann part, across its
      // edges to cells of the same part and the same smooth piece (material),
      // half of each edge to each side. With a_F = |T|/|F| the extent of the
      // cell across the edge F, sum_F a_F/2 int_F [d_nu f]^2 measures
      // |f - f_h|^2_{H^1(T)} and sum_F a_F^3/(2 pi^2) int_F [d_nu f]^2
      // measures ||f - f_h||^2_{L^2(T)}, with the Poincare constant a/pi,
      // also on elongated cells; the norms of the traces weight them by
      // a = min_F a_F: a ||e||^2_{L^2(T)} for the flux and a |e|^2_{H^1(T)}
      // for the potential. With an error dump they are
      // computed and written in any case.
      const char *dump_requested = std::getenv("PIBEM_MIXED_ERROR_DUMP");
      // The smallest extent of a cell across its edges, min_F |T|/|F|.
      const auto cell_extent = [](const auto &cell) {
        double a = 1e300;
        for (const unsigned int face : cell->face_indices())
          a = std::min(a, cell->measure() / cell->face(face)->measure());
        return a;
      };
      Vector<double> jump_indicator;
      if (mixed_galerkin_error_indicator == "jumps" ||
          dump_requested != nullptr)
        {
          const auto &tria = dh.get_triangulation();
          jump_indicator.reinit(tria.n_active_cells());
          const QGauss<dim - 2> face_quadrature(fe->degree + 1);
          const unsigned int    nq = face_quadrature.size();
          const UpdateFlags flags  = update_gradients | update_normal_vectors |
                                    update_quadrature_points |
                                    update_JxW_values;
          FEFaceValues<dim - 1, dim> here(*mapping,
                                          *fe,
                                          face_quadrature,
                                          flags);
          FEFaceValues<dim - 1, dim> there(*mapping,
                                           *fe,
                                           face_quadrature,
                                           flags);
          // The conormal derivative of the trace at the quadrature points.
          const auto derivative = [&](const FEValuesBase<dim - 1, dim> &v,
                                      const auto                       &cell,
                                      const Vector<double>             &f) {
            const auto         &dofs = indices_of(cell);
            std::vector<double> d(nq, 0.);
            for (unsigned int q = 0; q < nq; ++q)
              {
                Tensor<1, dim> g;
                for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                  g += f[dofs[i]] * v.shape_grad(i, q);
                d[q] = g * v.normal_vector(q);
              }
            return d;
          };
          // int_F [d_nu f]^2, the quadrature points of the two sides matched
          // in the same or the reversed order.
          const auto jump = [&](const FEValuesBase<dim - 1, dim> &a,
                                const auto                       &cell_a,
                                const FEValuesBase<dim - 1, dim> &b,
                                const auto                       &cell_b,
                                const Vector<double>             &f,
                                const char                       *kind) {
            const std::vector<double> da   = derivative(a, cell_a, f);
            const std::vector<double> db   = derivative(b, cell_b, f);
            double                    same = 0, reversed = 0;
            for (unsigned int q = 0; q < nq; ++q)
              {
                same += a.quadrature_point(q).distance(b.quadrature_point(q));
                reversed += a.quadrature_point(q).distance(
                  b.quadrature_point(nq - 1 - q));
              }
            const double length =
              a.quadrature_point(0).distance(a.quadrature_point(nq - 1));
            if (std::min(same, reversed) > 1e-6 * nq * length)
              {
                std::ostringstream message;
                message << "Error indicator: the quadrature points of the two "
                           "sides of an edge do not match ("
                        << kind << ", cells at " << cell_a->center() << " and "
                        << cell_b->center() << "):";
                for (unsigned int q = 0; q < nq; ++q)
                  message << " [" << a.quadrature_point(q) << " | "
                          << b.quadrature_point(q) << "]";
                AssertThrow(false, ExcMessage(message.str()));
              }
            double sum = 0;
            for (unsigned int q = 0; q < nq; ++q)
              {
                const double j = da[q] + db[same <= reversed ? q : nq - 1 - q];
                sum += j * j * a.JxW(q);
              }
            return sum;
          };
          // An edge with a hanging node: on the exact geometry the hanging
          // vertex need not lie at the midpoint of the reference edge of the
          // coarse cell, so the coarse side is evaluated at the quadrature
          // points of the fine edge, pulled back onto the mapped edge of the
          // coarse cell (samples, then Newton in the edge parameter), with
          // the conormal of the fine side reversed.
          const auto jump_hanging = [&](const FEValuesBase<dim - 1, dim> &fine,
                                        const auto           &fine_cell,
                                        const auto           &coarse,
                                        const unsigned int    coarse_face,
                                        const Vector<double> &f) {
            const std::vector<double> d_fine  = derivative(fine, fine_cell, f);
            const auto                on_face = [&](const double t) {
              return coarse_face < 2 ?
                                      Point<dim - 1>(double(coarse_face), t) :
                                      Point<dim - 1>(t, double(coarse_face - 2));
            };
            const auto x_of = [&](const double t) {
              return mapping->transform_unit_to_real_cell(coarse, on_face(t));
            };
            std::vector<Point<dim - 1>> unit(nq);
            for (unsigned int q = 0; q < nq; ++q)
              {
                const Point<dim> target = fine.quadrature_point(q);
                double           t = 0, gap = target.distance(x_of(0.));
                for (unsigned int k = 1; k <= 16; ++k)
                  if (target.distance(x_of(k / 16.)) < gap)
                    {
                      t   = k / 16.;
                      gap = target.distance(x_of(t));
                    }
                for (unsigned int step = 0; step < 30; ++step)
                  {
                    const double lo = std::max(0., t - 1e-7),
                                 hi = std::min(1., t + 1e-7);
                    const Tensor<1, dim> tangent =
                      (x_of(hi) - x_of(lo)) / (hi - lo);
                    const double next =
                      std::clamp(t + (target - x_of(t)) * tangent /
                                       tangent.norm_square(),
                                 0.,
                                 1.);
                    const bool done = std::abs(next - t) < 1e-13;
                    t               = next;
                    if (done)
                      break;
                  }
                unit[q] = on_face(t);
              }
            FEValues<dim - 1, dim> values(*mapping,
                                          *fe,
                                          Quadrature<dim - 1>(unit),
                                          update_gradients);
            values.reinit(coarse);
            const auto &dofs = indices_of(coarse);
            double      sum  = 0;
            for (unsigned int q = 0; q < nq; ++q)
              {
                Tensor<1, dim> g;
                for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                  g += f[dofs[i]] * values.shape_grad(i, q);
                const double j = d_fine[q] - g * fine.normal_vector(q);
                sum += j * j * fine.JxW(q);
              }
            return sum;
          };
          const auto same_piece = [&](const auto &a, const auto &b) {
            return is_dirichlet_cell(a) == is_dirichlet_cell(b) &&
                   a->material_id() == b->material_id();
          };
          for (const auto &cell : dh.active_cell_iterators())
            {
              if (cell->active_cell_index() % n_mpi_processes !=
                  this_mpi_process)
                continue;
              // The jumps of all parts.
              const bool                         d    = is_dirichlet_cell(cell);
              const std::vector<Vector<double>> &f    = d ? t_full : u_full;
              double                             sum  = 0;
              const double                       area = cell->measure();
              // The weight of an edge: a_F/2 for the potential, a_F^3/(2 pi^2)
              // for the flux.
              const bool l2     = mixed_galerkin_indicator_norm == "L2";
              const auto weight = [&](const unsigned int face) {
                const double a = area / cell->face(face)->measure();
                return 0.5 * (d || l2 ? a * a * a / (M_PI * M_PI) : a);
              };
              for (const unsigned int face : cell->face_indices())
                {
                  if (cell->at_boundary(face))
                    continue;
                  if (cell->face(face)->has_children())
                    for (unsigned int s = 0; s < cell->face(face)->n_children();
                         ++s)
                      {
                        const auto child =
                          cell->neighbor_child_on_subface(face, s);
                        if (!same_piece(cell, child))
                          continue;
                        unsigned int child_face = numbers::invalid_unsigned_int;
                        for (const unsigned int g : child->face_indices())
                          if (!child->at_boundary(g) &&
                              child->neighbor(g) == cell)
                            child_face = g;
                        AssertThrow(child_face != numbers::invalid_unsigned_int,
                                    ExcInternalError());
                        there.reinit(child, child_face);
                        for (const auto &f_part : f)
                          sum += weight(face) *
                                 jump_hanging(there, child, cell, face, f_part);
                      }
                  else
                    {
                      const auto neighbor = cell->neighbor(face);
                      if (!same_piece(cell, neighbor))
                        continue;
                      here.reinit(cell, face);
                      if (cell->neighbor_is_coarser(face))
                        for (const auto &f_part : f)
                          sum +=
                            weight(face) *
                            jump_hanging(
                              here,
                              cell,
                              neighbor,
                              cell->neighbor_of_coarser_neighbor(face).first,
                              f_part);
                      else
                        {
                          there.reinit(neighbor,
                                       cell->neighbor_of_neighbor(face));
                          for (const auto &f_part : f)
                            sum += weight(face) * jump(here,
                                                       cell,
                                                       there,
                                                       neighbor,
                                                       f_part,
                                                       "same level");
                        }
                    }
                }
              jump_indicator[cell->active_cell_index()] =
                (l2 ? 1. : cell_extent(cell)) * sum;
            }
          Utilities::MPI::sum(jump_indicator, mpi_communicator, jump_indicator);
        }
      std::vector<double> cell_squared_error(
        dh.get_triangulation().n_active_cells(), 0.);
      // The squared L2 norms of the exact flux on the Dirichlet part and of
      // the exact potential on the Neumann part.
      double part_norm_squared[2] = {0., 0.};

      // L2 errors: of the flux on the Dirichlet part, of the potential on the
      // Neumann part.
      {
        const QGauss<dim - 1>  error_quadrature(fe->degree + 4);
        FEValues<dim - 1, dim> error_values(*mapping,
                                            *fe,
                                            error_quadrature,
                                            update_values |
                                              update_normal_vectors |
                                              update_quadrature_points |
                                              update_JxW_values);
        FEValues<dim - 1, dim> error_data_values(*data_mapping,
                                                 *fe,
                                                 error_quadrature,
                                                 update_normal_vectors |
                                                   update_quadrature_points);
        // PIBEM_MIXED_ERROR_DUMP=file: one line per cell, its center, whether
        // it is a Dirichlet cell and touches a double node, its squared
        // errors and squared norm, and the squared error of the best
        // approximation of the exact values by the shape functions of the
        // cell alone; then the largest errors and exact value at the
        // quadrature points and whether the cell has a hanging node.
        const char   *dump_name = std::getenv("PIBEM_MIXED_ERROR_DUMP");
        std::ofstream dump;
        if (dump_name != nullptr && this_mpi_process == 0)
          dump.open(dump_name);
        // The errors of each part.
        for (unsigned int p = 0; p < n_parts; ++p)
          {
            double flux_error = 0, flux_norm = 0, potential_error = 0,
                   potential_norm = 0, flux_max = 0, potential_max = 0,
                   flux_error_edge = 0, flux_norm_edge = 0,
                   robin_flux_error = 0, robin_flux_norm = 0;
            Point<dim>     flux_where, potential_where;
            Vector<double> g(dim);
            for (const auto &cell : dh.active_cell_iterators())
              {
                const double cell_error_before = flux_error + potential_error;
                const double cell_norm_before  = flux_norm + potential_norm;
                FullMatrix<double> local_mass(fe->dofs_per_cell);
                Vector<double>     local_rhs(fe->dofs_per_cell);
                double             local_square = 0;
                error_values.reinit(cell);
                const FEValues<dim - 1, dim> &error_data =
                  separate_data ?
                    (error_data_values.reinit(cell), error_data_values) :
                    error_values;
                const auto &cell_dofs = indices_of(cell);
                const bool  dirichlet = is_dirichlet_cell(cell);
                bool        at_edge   = false;
                for (const auto e : cell_dofs)
                  if (double_nodes_set[original[e]].size() > 1 ||
                      indices_at[original[e]].size() > 1)
                    at_edge = true;
                bool hanging_cell = false;
                for (const auto e : cell_dofs)
                  if (role[e] == hanging)
                    hanging_cell = true;
                double              cell_max_error = 0, cell_max_exact = 0;
                std::vector<double> cell_exact(error_quadrature.size());
                for (unsigned int q = 0; q < error_quadrature.size(); ++q)
                  {
                    double value = 0;
                    for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                      value +=
                        error_values.shape_value(i, q) *
                        (dirichlet ? t_full[p] : u_full[p])[cell_dofs[i]];
                    double exact_value;
                    if (dirichlet)
                      {
                        on_cell(*gradient[p], cell)
                          .vector_value(error_data.quadrature_point(q), g);
                        exact_value = 0;
                        for (unsigned int d = 0; d < dim; ++d)
                          exact_value += g[d] * error_data.normal_vector(q)[d];
                        flux_error += (value - exact_value) *
                                      (value - exact_value) *
                                      error_values.JxW(q);
                        if (dump.is_open())
                          {
                            for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                              {
                                for (unsigned int j = 0; j < fe->dofs_per_cell;
                                     ++j)
                                  local_mass(i, j) +=
                                    error_values.shape_value(i, q) *
                                    error_values.shape_value(j, q) *
                                    error_values.JxW(q);
                                local_rhs(i) += error_values.shape_value(i, q) *
                                                exact_value *
                                                error_values.JxW(q);
                              }
                            local_square +=
                              exact_value * exact_value * error_values.JxW(q);
                          }
                        flux_norm +=
                          exact_value * exact_value * error_values.JxW(q);
                        if (at_edge)
                          {
                            flux_error_edge += (value - exact_value) *
                                               (value - exact_value) *
                                               error_values.JxW(q);
                            flux_norm_edge +=
                              exact_value * exact_value * error_values.JxW(q);
                          }
                        if (std::abs(value - exact_value) > flux_max)
                          {
                            flux_max   = std::abs(value - exact_value);
                            flux_where = error_values.quadrature_point(q);
                          }
                      }
                    else
                      {
                        exact_value = on_cell(*potential[p], cell)
                                        .value(error_data.quadrature_point(q));
                        potential_error += (value - exact_value) *
                                           (value - exact_value) *
                                           error_values.JxW(q);
                        potential_norm +=
                          exact_value * exact_value * error_values.JxW(q);
                        if (std::abs(value - exact_value) > potential_max)
                          {
                            potential_max   = std::abs(value - exact_value);
                            potential_where = error_values.quadrature_point(q);
                          }
                        // On the Robin part the flux g/b - (a/b) u as well.
                        if (has_robin && is_robin_cell(cell))
                          {
                            double flux_value = 0, exact_flux = 0;
                            for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                              flux_value += error_values.shape_value(i, q) *
                                            t_full[p][cell_dofs[i]];
                            on_cell(*gradient[p], cell)
                              .vector_value(error_data.quadrature_point(q), g);
                            for (unsigned int d = 0; d < dim; ++d)
                              exact_flux +=
                                g[d] * error_data.normal_vector(q)[d];
                            robin_flux_error += (flux_value - exact_flux) *
                                                (flux_value - exact_flux) *
                                                error_values.JxW(q);
                            robin_flux_norm +=
                              exact_flux * exact_flux * error_values.JxW(q);
                          }
                      }
                    cell_exact[q] = exact_value;
                    cell_max_error =
                      std::max(cell_max_error, std::abs(value - exact_value));
                    cell_max_exact =
                      std::max(cell_max_exact, std::abs(exact_value));
                  }
                cell_squared_error[cell->active_cell_index()] +=
                  flux_error + potential_error - cell_error_before;
                if (dump.is_open())
                  {
                    double best = 0, best_max = 0;
                    if (dirichlet)
                      {
                        Vector<double> coefficients(local_rhs);
                        local_mass.gauss_jordan();
                        local_mass.vmult(coefficients, local_rhs);
                        best =
                          std::max(local_square - (coefficients * local_rhs),
                                   0.);
                        for (unsigned int q = 0; q < error_quadrature.size();
                             ++q)
                          {
                            double b = 0;
                            for (unsigned int i = 0; i < fe->dofs_per_cell; ++i)
                              b += coefficients[i] *
                                   error_values.shape_value(i, q);
                            best_max =
                              std::max(best_max, std::abs(b - cell_exact[q]));
                          }
                      }
                    // Then, at the quadrature points of the cell, the largest
                    // error, the largest exact value and the largest error of
                    // the local best approximation, and whether the cell has a
                    // hanging node.
                    dump << cell->center() << ' ' << dirichlet << ' ' << at_edge
                         << ' '
                         << flux_error + potential_error - cell_error_before
                         << ' ' << flux_norm + potential_norm - cell_norm_before
                         << ' ' << best << ' ' << cell_max_error << ' '
                         << cell_max_exact << ' ' << best_max << ' '
                         << hanging_cell << ' '
                         << jump_indicator[cell->active_cell_index()] << '\n';
                  }
              }
            part_norm_squared[0] += flux_norm;
            part_norm_squared[1] += potential_norm;
            // Zero without a Dirichlet part (Robin conditions everywhere).
            pcout << "Mixed Galerkin problem" << part_name[p]
                  << ": flux on the Dirichlet part, relative L2 error "
                  << (flux_norm > 0 ? std::sqrt(flux_error / flux_norm) : 0.)
                  << "; potential on the Neumann part, relative L2 error "
                  << std::sqrt(potential_error / potential_norm) << std::endl
                  << "  flux on the cells at double nodes: absolute L2 error "
                  << std::sqrt(flux_error_edge) << " (norm "
                  << std::sqrt(flux_norm_edge) << "), elsewhere "
                  << std::sqrt(flux_error - flux_error_edge) << " (norm "
                  << std::sqrt(flux_norm - flux_norm_edge) << ")" << std::endl
                  << "  absolute L2 errors: flux " << std::sqrt(flux_error)
                  << " (norm " << std::sqrt(flux_norm) << "), potential "
                  << std::sqrt(potential_error) << " (norm "
                  << std::sqrt(potential_norm) << ")" << std::endl
                  << "  largest error of the flux " << flux_max << " at "
                  << flux_where << ", of the potential " << potential_max
                  << " at " << potential_where << std::endl;
            if (has_robin)
              pcout << "Mixed Galerkin problem" << part_name[p]
                    << ": flux on the Robin part, relative L2 error "
                    << std::sqrt(robin_flux_error / robin_flux_norm)
                    << std::endl;
          }
      }

      // The indicators that adaptive_refinement() uses, and their sums on the
      // two parts.
      if (mixed_galerkin_error_indicator != "none")
        {
          mixed_indicators.reinit(dh.get_triangulation().n_active_cells());
          double sums[2] = {0, 0};
          for (const auto &cell : dh.active_cell_iterators())
            {
              const unsigned int c = cell->active_cell_index();
              const double       h = cell_extent(cell);
              const bool         d = is_dirichlet_cell(cell);
              const bool jumps     = mixed_galerkin_error_indicator == "jumps";
              if (mixed_galerkin_indicator_norm == "L2")
                mixed_indicators[c] =
                  (jumps ? jump_indicator[c] : cell_squared_error[c]) /
                  part_norm_squared[d ? 0 : 1];
              else
                mixed_indicators[c] = jumps ? jump_indicator[c] :
                                              (d ? h * cell_squared_error[c] :
                                                   cell_squared_error[c] / h);
              sums[d ? 0 : 1] += mixed_indicators[c];
            }
          pcout << "Mixed Galerkin problem: error indicator ("
                << mixed_galerkin_error_indicator << ", "
                << mixed_galerkin_indicator_norm << "): flux part "
                << std::sqrt(sums[0]) << ", potential part "
                << std::sqrt(sums[1]) << ", total "
                << std::sqrt(sums[0] + sums[1]) << ", on "
                << dh.get_triangulation().n_active_cells() << " cells"
                << std::endl;
        }

      // The operators stay for the next component on the same mesh; the
      // imaginary part of a complex problem is the component after the
      // current one.
      if (current_component + n_parts >= n_components)
        {
          single_layer.clear();
          double_layer.clear();
          hypersingular.clear();
          single_layer_imag.clear();
          double_layer_imag.clear();
          hypersingular_imag.clear();
          calderon.reset();
          dense_lu.clear();
          dense_lu_data.clear();
          mixed_operators_size = 0;
        }
    }
  else
    {
      (void)phi;
      (void)dphi_dn;
      (void)potential;
      (void)gradient;
      AssertThrow(false,
                  ExcMessage("The mixed Galerkin problem is implemented in "
                             "3D only."));
    }
}


#define INSTANTIATE(dim)                                 \
  template void BEMProblem<dim>::factorize_mixed_system( \
    const std::vector<char> &,                           \
    const std::vector<types::global_dof_index> &,        \
    const std::vector<char> &,                           \
    const Vector<double> &,                              \
    const Vector<double> &,                              \
    const SparseMatrix<double> &,                        \
    const IndexSet &,                                    \
    const double)
INSTANTIATE(2);
INSTANTIATE(3);
#undef INSTANTIATE

template void
BEMProblem<2>::solve_galerkin_mixed(
  const std::vector<TrilinosWrappers::MPI::Vector *> &,
  const std::vector<TrilinosWrappers::MPI::Vector *> &,
  const std::vector<const Function<2> *> &,
  const std::vector<const Function<2> *> &);
template void
BEMProblem<3>::solve_galerkin_mixed(
  const std::vector<TrilinosWrappers::MPI::Vector *> &,
  const std::vector<TrilinosWrappers::MPI::Vector *> &,
  const std::vector<const Function<3> *> &,
  const std::vector<const Function<3> *> &);
