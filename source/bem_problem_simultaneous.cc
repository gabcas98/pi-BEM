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
// The complex collocation problems through the FMM with Preconditioner =
// BlockLowRank: some of them, with the same matrix, are solved together.

#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>

#include "../include/bem_problem.h"
#include "../include/block_gcr.h"

// The timer of the solvers, in bem_problem.cc
extern Teuchos::RCP<Teuchos::Time> LacSolveTime;

namespace
{
  using number = std::complex<double>;

  // The values of the own rows of some vectors, whole on every process.
  class WholeVectors
  {
  public:
    WholeVectors(const IndexSet &owned, const MPI_Comm comm)
      : comm(comm)
      , own(owned.begin(), owned.end())
    {
      for (const auto &list : Utilities::MPI::all_gather(comm, own))
        {
          order.insert(order.end(), list.begin(), list.end());
          counts.push_back(list.size());
        }
    }

    // From the vectors one after the other to the vectors side by side.
    void
    gather(const unsigned int         n_vectors,
           const std::vector<number> &local,
           std::vector<number>       &whole)
    {
      send.resize(local.size());
      receive.resize(order.size() * n_vectors);
      for (unsigned int v = 0; v < n_vectors; ++v)
        for (std::size_t r = 0; r < own.size(); ++r)
          send[r * n_vectors + v] = local[v * own.size() + r];
      std::vector<int> sizes, starts;
      int              start = 0;
      for (const int count : counts)
        {
          sizes.push_back(count * n_vectors);
          starts.push_back(start);
          start += sizes.back();
        }
      const int ierr = MPI_Allgatherv(send.data(),
                                      send.size(),
                                      MPI_C_DOUBLE_COMPLEX,
                                      receive.data(),
                                      sizes.data(),
                                      starts.data(),
                                      MPI_C_DOUBLE_COMPLEX,
                                      comm);
      AssertThrowMPI(ierr);
      whole.resize(receive.size());
      for (std::size_t k = 0; k < order.size(); ++k)
        std::copy_n(receive.begin() + k * n_vectors,
                    n_vectors,
                    whole.begin() + std::size_t(order[k]) * n_vectors);
    }

    const MPI_Comm                             comm;
    const std::vector<types::global_dof_index> own;

  private:
    std::vector<types::global_dof_index> order;
    std::vector<int>                     counts;
    std::vector<number>                  send, receive;
  };

  // The real numbers of an array of complex ones, and back.
  void
  split(const std::vector<number> &from, std::vector<double> &to)
  {
    to.resize(2 * from.size());
    for (std::size_t i = 0; i < from.size(); ++i)
      {
        to[2 * i]     = from[i].real();
        to[2 * i + 1] = from[i].imag();
      }
  }
} // namespace



template <int dim>
bool
BEMProblem<dim>::solves_simultaneously() const
{
  return dim == 3 && solution_method == "FMA" &&
         boundary_integral_formulation == "collocation" &&
         preconditioner_type == "BlockLowRank";
}



template <int dim>
void
BEMProblem<dim>::begin_simultaneous_solutions()
{
  AssertThrow(!collect_solutions,
              ExcMessage("The previous simultaneous solutions have not been "
                         "computed."));
  complex_solutions.clear();
  collect_solutions = true;
}



template <int dim>
void
BEMProblem<dim>::solve_simultaneously()
{
  AssertThrow(collect_solutions,
              ExcMessage("begin_simultaneous_solutions() comes first."));
  collect_solutions = false;
  if (solves_simultaneously() && !complex_solutions.empty())
    solve_complex_solutions();
}



template <int dim>
void
BEMProblem<dim>::get_simultaneous_solution(
  const unsigned int             k,
  TrilinosWrappers::MPI::Vector &phi,
  TrilinosWrappers::MPI::Vector &phi_imag,
  TrilinosWrappers::MPI::Vector &dphi_dn,
  TrilinosWrappers::MPI::Vector &dphi_dn_imag) const
{
  AssertThrow(!collect_solutions && k < complex_solutions.size(),
              ExcMessage("This solution has not been computed."));
  phi          = complex_solutions[k].phi;
  phi_imag     = complex_solutions[k].phi_imag;
  dphi_dn      = complex_solutions[k].dphi_dn;
  dphi_dn_imag = complex_solutions[k].dphi_dn_imag;
}



template <int dim>
void
BEMProblem<dim>::add_complex_solution(
  const TrilinosWrappers::MPI::Vector &phi,
  const TrilinosWrappers::MPI::Vector &phi_imag,
  const TrilinosWrappers::MPI::Vector &dphi_dn,
  const TrilinosWrappers::MPI::Vector &dphi_dn_imag,
  const TrilinosWrappers::MPI::Vector &tmp_rhs,
  const TrilinosWrappers::MPI::Vector &tmp_rhs_imag)
{
  // The matrix has the constraints of the real part, and the coefficients of
  // the Robin condition: they are those of the first solution.
  compute_constraints(constr_cpu_set, constraints, tmp_rhs);
  set_current_phi_component(current_component + 1);
  compute_constraints(constr_cpu_set, constraints_imag, tmp_rhs_imag);
  set_current_phi_component(current_component - 1);
  if (robin_flux_operator)
    robin_flux_operator->set_robin_coefficient(robin_matrix_diagonal,
                                               robin_matrix_diagonal_imag);
  const std::vector<double> data = complex_system_data();
  if (complex_solutions.empty())
    {
      complex_solutions_data              = data;
      complex_solutions_robin_diagonal[0] = robin_matrix_diagonal;
      complex_solutions_robin_diagonal[1] = robin_matrix_diagonal_imag;
      complex_solutions_constraints.copy_from(constraints);
    }
  AssertThrow(Utilities::MPI::max(data != complex_solutions_data ? 1u : 0u,
                                  mpi_communicator) == 0,
              ExcMessage("The simultaneous solutions must have the same "
                         "types of nodes, Robin coefficients a/b and "
                         "constraints."));

  complex_solutions.push_back(
    {phi, phi_imag, dphi_dn, dphi_dn_imag, {}, {}, {}, {}});
  ComplexSolution &solution = complex_solutions.back();
  for (const auto i : this_cpu_set)
    {
      const number datum(tmp_rhs(i), tmp_rhs_imag(i));
      const bool   robin = robin_nodes(i) == 1;
      const number robin_term =
        robin ? number(robin_rhs(i), robin_rhs_imag(i)) : number();
      solution.known_phi.push_back(dirichlet_nodes(i) == 1 ? datum : number());
      solution.known_dphi_dn.push_back(neumann_nodes(i) == 1 ? datum :
                                                               robin_term);
      solution.robin_term.push_back(robin_term);
      solution.inhomogeneity.push_back(
        constraints.is_constrained(i) ?
          number(constraints.get_inhomogeneity(i),
                 constraints_imag.get_inhomogeneity(i)) :
          number());
    }
}



template <int dim>
void
BEMProblem<dim>::solve_complex_solutions()
{
  if constexpr (dim == 3)
    {
      Teuchos::TimeMonitor LocalTimer(*LacSolveTime);
      const unsigned int   n_vectors = complex_solutions.size();

      robin_matrix_diagonal      = complex_solutions_robin_diagonal[0];
      robin_matrix_diagonal_imag = complex_solutions_robin_diagonal[1];
      constraints.copy_from(complex_solutions_constraints);
      if (robin_flux_operator)
        robin_flux_operator->set_robin_coefficient(robin_matrix_diagonal,
                                                   robin_matrix_diagonal_imag);
      if (kernel_type == "laplace")
        compute_alpha();
      else
        alpha = laplace_alpha;
      if (gradient_recovery == "hypersingular")
        compute_hypersingular_free_coeffs();
      assemble_block_low_rank_preconditioner();

      WholeVectors      whole(this_cpu_set, mpi_communicator);
      const std::size_t n_own = whole.own.size(), n_dofs = dh.n_dofs();

      // N phi - D dphi_dn + alpha phi on the own rows, from the own values of
      // phi and of the part of dphi_dn that is not T phi - (a/b) phi. All
      // arrays have one vector after the other but for the whole ones.
      std::vector<number>  whole_phi, whole_flux;
      std::vector<double>  real_phi, real_flux, real_products;
      const Vector<double> robin(robin_nodes), a_b(robin_matrix_diagonal),
        a_b_imag(robin_matrix_diagonal_imag);
      const auto apply = [&](const unsigned int         k,
                             const std::vector<number> &phi,
                             const std::vector<number> &dphi_dn,
                             const bool                 robin_part,
                             std::vector<number>       &dst) {
        whole.gather(k, phi, whole_phi);
        whole.gather(k, dphi_dn, whole_flux);
        if (robin_part)
          {
            for (std::size_t i = 0; i < n_dofs; ++i)
              if (robin[i] == 1)
                for (unsigned int v = 0; v < k; ++v)
                  whole_flux[i * k + v] -=
                    number(a_b[i], a_b_imag[i]) * whole_phi[i * k + v];
            if (robin_flux_operator)
              {
                // T acts on the functions on the Robin nodes: the others have
                // no unknown potential in its rows.
                robin_flux_operator->vmult_add(
                  whole_flux, whole_phi, k, this_cpu_set, mpi_communicator);
              }
          }
        split(whole_phi, real_phi);
        split(whole_flux, real_flux);
        collocation_fmm.vmult(2 * k, real_phi, real_flux, real_products);
        dst.resize(n_own * k);
        for (std::size_t r = 0; r < n_own; ++r)
          for (unsigned int v = 0; v < k; ++v)
            dst[v * n_own + r] =
              number(real_products[2 * (r * k + v)],
                     real_products[2 * (r * k + v) + 1]) +
              double(alpha(whole.own[r])) * phi[v * n_own + r];
      };

      // The right-hand sides.
      std::vector<number> known_phi, known_flux, rhs, x;
      for (const ComplexSolution &solution : complex_solutions)
        {
          known_phi.insert(known_phi.end(),
                           solution.known_phi.begin(),
                           solution.known_phi.end());
          known_flux.insert(known_flux.end(),
                            solution.known_dphi_dn.begin(),
                            solution.known_dphi_dn.end());
        }
      apply(n_vectors, known_phi, known_flux, false, rhs);
      for (unsigned int v = 0; v < n_vectors; ++v)
        for (std::size_t r = 0; r < n_own; ++r)
          rhs[v * n_own + r] = constraints.is_constrained(whole.own[r]) ?
                                 complex_solutions[v].inhomogeneity[r] :
                                 -rhs[v * n_own + r];

      std::vector<bool> dirichlet(n_own);
      for (std::size_t r = 0; r < n_own; ++r)
        dirichlet[r] = dirichlet_nodes(whole.own[r]) == 1;
      std::vector<number>      phi, flux, whole_src;
      const BlockGCR::Operator matrix = [&](const unsigned int         k,
                                            const std::vector<number> &src,
                                            std::vector<number>       &dst) {
        phi = src;
        flux.assign(src.size(), number());
        for (unsigned int v = 0; v < k; ++v)
          for (std::size_t r = 0; r < n_own; ++r)
            if (dirichlet[r])
              std::swap(phi[v * n_own + r], flux[v * n_own + r]);
        apply(k, phi, flux, true, dst);
        // On the constrained rows x_i - sum_j w_j x_j
        whole.gather(k, src, whole_src);
        for (std::size_t r = 0; r < n_own; ++r)
          if (constraints.is_constrained(whole.own[r]))
            for (unsigned int v = 0; v < k; ++v)
              {
                number &value = dst[v * n_own + r];
                value         = src[v * n_own + r];
                for (const auto &[j, weight] :
                     *constraints.get_constraint_entries(whole.own[r]))
                  value -= weight * whole_src[std::size_t(j) * k + v];
              }
      };
      std::vector<number>      values;
      const BlockGCR::Operator preconditioner =
        [&](const unsigned int         k,
            const std::vector<number> &src,
            std::vector<number>       &dst) {
          whole.gather(k, src, whole_src);
          values.resize(whole_src.size());
          for (std::size_t i = 0; i < n_dofs; ++i)
            for (unsigned int v = 0; v < k; ++v)
              values[v * n_dofs + i] = whole_src[i * k + v];
          block_low_rank_lu.solve(values, k);
          dst.resize(src.size());
          for (unsigned int v = 0; v < k; ++v)
            for (std::size_t r = 0; r < n_own; ++r)
              dst[v * n_own + r] = values[v * n_dofs + whole.own[r]];
        };

      BlockGCR::AdditionalData data;
      data.max_steps          = solver_control.max_steps();
      data.tolerance          = solver_control.tolerance();
      data.relative_tolerance = block_solver_relative_tolerance;
      Timer                  timer(mpi_communicator, true);
      const BlockGCR::Result result = BlockGCR::solve(
        matrix, preconditioner, x, rhs, n_vectors, data, mpi_communicator);
      timer.stop();
      double worst = 0;
      for (const double residual : result.relative_residuals)
        worst = std::max(worst, residual);
      pcout << "Block GCR: " << n_vectors << " systems in " << result.n_steps
            << " steps, " << result.n_products << " products, "
            << timer.wall_time()
            << " s; largest unpreconditioned relative residual " << worst
            << std::endl;
      AssertThrow(result.converged,
                  ExcMessage(
                    "The block GCR has not converged: after " +
                    std::to_string(result.n_steps) +
                    " steps the largest relative residual is " +
                    std::to_string(worst) +
                    ". The matrix may be nearly singular, as with folded "
                    "cells; otherwise reduce the Block low-rank tolerance."));
      collocation_fmm.print_statistics(pcout.get_stream());

      // The unknown part of the data on the boundary; the flux of the Robin
      // nodes is c/b - (a/b) phi + T phi.
      whole_flux.clear();
      if (robin_flux_operator)
        {
          phi = known_phi;
          for (unsigned int v = 0; v < n_vectors; ++v)
            for (std::size_t r = 0; r < n_own; ++r)
              if (!dirichlet[r])
                phi[v * n_own + r] = x[v * n_own + r];
          whole.gather(n_vectors, phi, whole_phi);
          whole_flux.assign(whole_phi.size(), number());
          robin_flux_operator->vmult_add(
            whole_flux, whole_phi, n_vectors, this_cpu_set, mpi_communicator);
        }
      for (unsigned int v = 0; v < n_vectors; ++v)
        {
          ComplexSolution &solution = complex_solutions[v];
          for (std::size_t r = 0; r < n_own; ++r)
            {
              const auto   i     = whole.own[r];
              const number value = x[v * n_own + r];
              if (dirichlet[r])
                {
                  solution.dphi_dn(i)      = value.real();
                  solution.dphi_dn_imag(i) = value.imag();
                  continue;
                }
              solution.phi(i)      = value.real();
              solution.phi_imag(i) = value.imag();
              if (neumann_nodes(i) == 1)
                continue;
              number flux_value =
                solution.robin_term[r] - number(a_b[i], a_b_imag[i]) * value;
              if (!whole_flux.empty())
                flux_value += whole_flux[std::size_t(i) * n_vectors + v];
              solution.dphi_dn(i)      = flux_value.real();
              solution.dphi_dn_imag(i) = flux_value.imag();
            }
          for (auto *vector : {&solution.phi,
                               &solution.phi_imag,
                               &solution.dphi_dn,
                               &solution.dphi_dn_imag})
            vector->compress(VectorOperation::insert);
        }
    }
}

#define INSTANTIATE(dim)                                         \
  template bool BEMProblem<dim>::solves_simultaneously() const;  \
  template void BEMProblem<dim>::begin_simultaneous_solutions(); \
  template void BEMProblem<dim>::solve_simultaneously();         \
  template void BEMProblem<dim>::get_simultaneous_solution(      \
    const unsigned int,                                          \
    TrilinosWrappers::MPI::Vector &,                             \
    TrilinosWrappers::MPI::Vector &,                             \
    TrilinosWrappers::MPI::Vector &,                             \
    TrilinosWrappers::MPI::Vector &) const;                      \
  template void BEMProblem<dim>::add_complex_solution(           \
    const TrilinosWrappers::MPI::Vector &,                       \
    const TrilinosWrappers::MPI::Vector &,                       \
    const TrilinosWrappers::MPI::Vector &,                       \
    const TrilinosWrappers::MPI::Vector &,                       \
    const TrilinosWrappers::MPI::Vector &,                       \
    const TrilinosWrappers::MPI::Vector &);                      \
  template void BEMProblem<dim>::solve_complex_solutions();

INSTANTIATE(2)
INSTANTIATE(3)
