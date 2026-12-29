// ---------------------------------------------------------------------
//
// Copyright (C) 2014 - 2020 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// Authors: Nicola Giuliani, Andrea Mola, Luca Heltai

#ifndef bem_problem_h
#define bem_problem_h
// @sect3{Include files}

// The program starts with including a bunch
// of include files that we will use in the
// various parts of the program.

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/function.h>
#include <deal.II/base/observer_pointer.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/quadrature_selector.h>
#include <deal.II/base/types.h>
#include <deal.II/base/utilities.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe_field.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/fe/mapping_q1_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/trilinos_block_sparse_matrix.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <atomic>


// #include <deal.II/lac/petsc_vector.h>
// #include <deal.II/lac/petsc_parallel_vector.h>
// #include <deal.II/lac/petsc_parallel_sparse_matrix.h>
// #include <deal.II/lac/petsc_solver.h>
// #include <deal.II/lac/petsc_precondition.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe_field.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/fe/mapping_q1_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

// And here are a few C++ standard header
// files that we will need:


#include <mpi.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>

#include "../include/bem_fma.h"
#include "../include/block_low_rank_lu.h"
#include "../include/cad_projectors.h"
#include "../include/collocation_fmm_operator.h"
#include "../include/collocation_panels.h"
#include "../include/computational_domain.h"
#include "../include/constrained_matrix.h"
#include "../include/dense_complex_lu.h"
#include "../include/galerkin_calderon_fmm_operator.h"
#include "../include/galerkin_fmm_operator.h"
#include "../include/near_field_preconditioner.h"
#include "../include/projected_mapping.h"
#include "../include/projected_quadrature.h"
#include "../include/robin_flux_operator.h"
#include "../include/two_level_preconditioner.h"

using namespace dealii;

/**
 * - BEMProblem. This class is the core of the BEM simulation
 *   - it receives the variables vector filled in with the proper boundary
 * condition;
 *   - it creates the codimension 1 functional space setting up the BEM;
 *   - it solves the system using a preconditioned parallel GMRES solver;
 *   - it eventually interacts with the FMM accelerator.
 */
template <int dim>
class BEMProblem : public ParameterAcceptor
{
public:
  typedef typename DoFHandler<dim - 1, dim>::active_cell_iterator cell_it;

  /// Create a problem on comp_dom and comm with n_components real storage
  /// components. A complex potential occupies two consecutive components.
  BEMProblem(ComputationalDomain<dim> &comp_dom,
             const MPI_Comm            comm         = MPI_COMM_WORLD,
             unsigned int              n_components = 1);

  void

  solve(TrilinosWrappers::MPI::Vector       &phi,
        TrilinosWrappers::MPI::Vector       &dphi_dn,
        const TrilinosWrappers::MPI::Vector &tmp_rhs,
        const Function<dim>                 *dirichlet_function = nullptr,
        const Function<dim>                 *dirichlet_gradient = nullptr,
        bool                                 reset_matrix       = true);

  /// Solve for potential and normal derivative using real vectors. The overload
  /// with imaginary vectors solves a complex problem as a two-block real
  /// system. All ranks in the communicator must participate. With
  /// reset_matrix=false, reuse previously assembled integral operators; mesh,
  /// mapping, quadrature and discretization must be unchanged. Boundary data
  /// must already be prepared. The Galerkin formulation needs the analytical
  /// data of the real and of the imaginary part, as the real overload.
  void
  solve(TrilinosWrappers::MPI::Vector              &phi,
        TrilinosWrappers::MPI::Vector              &phi_imag,
        TrilinosWrappers::MPI::Vector              &dphi_dn,
        TrilinosWrappers::MPI::Vector              &dphi_dn_imag,
        const TrilinosWrappers::MPI::Vector        &tmp_rhs,
        const TrilinosWrappers::MPI::Vector        &tmp_rhs_imag,
        const std::array<const Function<dim> *, 2> &dirichlet_functions =
          {{nullptr, nullptr}},
        const std::array<const Function<dim> *, 2> &dirichlet_gradients =
          {{nullptr, nullptr}},
        bool reset_matrix = true);

  /**
   * Complex problems with the same matrix, such as the potentials of a body
   * that moves in waves, solved together: between
   * begin_simultaneous_solutions() and solve_simultaneously() the calls of
   * the complex solve() are collected, and the vectors they return have no
   * solution yet; then get_simultaneous_solution() gives that of the call k.
   * The problems must have the same types of nodes and the same coefficients
   * a/b of the Robin condition; the data of the previous collection are lost.
   *
   * With Solution method = FMA and Preconditioner = BlockLowRank all systems
   * are solved by one BlockGCR, in much less time than one by one; with the
   * others each call solves its own system as usual, so that the program need
   * not distinguish them. Collective.
   */
  void
  begin_simultaneous_solutions();

  void
  solve_simultaneously();

  void
  get_simultaneous_solution(const unsigned int             k,
                            TrilinosWrappers::MPI::Vector &phi,
                            TrilinosWrappers::MPI::Vector &phi_imag,
                            TrilinosWrappers::MPI::Vector &dphi_dn,
                            TrilinosWrappers::MPI::Vector &dphi_dn_imag) const;

  /// The number of calls of solve() since begin_simultaneous_solutions().
  unsigned int
  n_simultaneous_solutions() const
  {
    return complex_solutions.size();
  }

  /// This function takes care of the proper initialization of all the elements
  /// needed by the bem problem class. Since we need to sum elements associated
  /// with scalar and vectorial Finite Element spaces we have chosen to renumber
  /// the dofs and force the the IndexSet for the parallel partitioning to be
  /// consistent. Without this enforcing we are getting in trouble with ghost
  /// elements. We set up the two TrilinosSparsityPattern to be used in our
  /// computations (assemble system and compute_normals-gradients).
  void
  reinit();

  const Quadrature<dim - 1>
  get_quasi_singular_quadrature(
    const typename DoFHandler<dim - 1, dim>::active_cell_iterator &cell,
    const Mapping<dim - 1, dim>                                   &mapping,
    const Point<dim>                                              &singularity,
    const Point<dim - 1> &ref_projection,
    const unsigned int    exponent,
    const unsigned int    quadrature_order_override = 0,
    const double          normalized_distance =
      std::numeric_limits<double>::infinity()) const;

  /// The same in 3D from the position of the reference points of the cell.
  Quadrature<2>
  get_quasi_singular_quadrature(
    const std::function<Point<3>(const Point<2> &)> &position,
    const Point<3>                                  &singularity,
    const Point<2>                                  &ref_projection,
    const unsigned int                               exponent,
    const unsigned int                               quadrature_order,
    const double                                     normalized_distance) const;

  /// The rule of a collocation row on a cell.
  enum class CollocationRule
  {
    regular,
    quasi_singular,
    singular
  };

  /// What the adaptive rules of the collocation rows did, counted by the
  /// threads that integrate them.
  struct CollocationRuleStatistics
  {
    std::atomic<unsigned int> adaptive_singular_interactions{0},
      adaptive_quasi_neumann_interactions{0},
      adaptive_quasi_dirichlet_interactions{0},
      adaptive_unconverged_singular_neumann{0},
      adaptive_unconverged_singular_dirichlet{0},
      adaptive_unconverged_quasi_neumann{0},
      adaptive_unconverged_quasi_dirichlet{0}, adaptive_largest_order_used{0};

    void
    raise_largest_order(const unsigned int order)
    {
      unsigned int largest = adaptive_largest_order_used.load();
      while (order > largest &&
             !adaptive_largest_order_used.compare_exchange_weak(largest, order))
        ;
    }
  };

  /**
   * The rows of the double-layer (Neumann) and single-layer (Dirichlet)
   * matrices of the collocation at the support point of i on a cell, with
   * the rule its distance asks for: singular if the cell holds i or a
   * double node of it, quasi-singular within the quasi-singular distance
   * ratio, and else the regular rule of regular_values, reinitialized on
   * the cell; without them the regular rows are left zero. Returns the
   * rule.
   *
   * If laplace_neumann_sum is given, it is set to the sum over the degrees
   * of freedom of the cell of the row of the double layer of the Laplace
   * kernel, with the same rule at the order the kernel took: summed over
   * the cells, minus the jump coefficient consistent with the rules. The
   * other kernels share the singular part of the Laplace kernel, so that
   * this coefficient cancels the error of the rules on a constant, as the
   * row sums of the double layer do for the Laplace kernel.
   */
  CollocationRule
  integrate_collocation_rows(
    const typename DoFHandler<dim - 1, dim>::active_cell_iterator &cell,
    const std::vector<types::global_dof_index> &local_dof_indices,
    const types::global_dof_index               i,
    const std::vector<Point<dim>>              &support_points,
    const FEValues<dim - 1, dim>               *regular_values,
    Vector<double>                             &neumann_row,
    Vector<double>                             &dirichlet_row,
    CollocationRuleStatistics                  &statistics,
    double *laplace_neumann_sum = nullptr) const;

  /// The same through collocation_panels, which must be available, in 3D:
  /// the same rules and the same rows up to rounding. The regular rows are
  /// left zero.
  CollocationRule
  integrate_panel_rows(
    const unsigned int                          cell_index,
    const std::vector<types::global_dof_index> &local_dof_indices,
    const types::global_dof_index               i,
    const Point<3>                             &support_point,
    Vector<double>                             &neumann_row,
    Vector<double>                             &dirichlet_row,
    CollocationRuleStatistics                  &statistics,
    double                                     *laplace_neumann_sum) const;

  /// Set up collocation_panels on the current mesh, if its mapping is a
  /// polynomial on every cell; returns whether it is available.
  bool
  setup_collocation_panels();

  /// The matrices of assemble_system() through collocation_panels.
  void
  assemble_collocation_panels(const std::vector<types::global_dof_index> &rows,
                              const std::vector<Point<dim>> &support_points,
                              std::vector<double>           &laplace_row_sums,
                              CollocationRuleStatistics     &statistics);

  /// This function compute a very specific case, a double node that has a
  /// dirichlet-dirichlet condition. In this case there is a constraint for
  /// the normal derivative since we want a conitnuos velocity thus a conitnuos
  /// total gradient. We have solved this problem using an analytical expression
  /// for these constraints. Since we need to know all the double nodes set we
  /// have kept this function serial. We stress that it needs to be called only
  /// once.
  void
  compute_constraints(IndexSet                            &c_cpu_set,
                      AffineConstraints<double>           &constraints,
                      const TrilinosWrappers::MPI::Vector &tmp_rhs);

  //  private:

  /// We declare the parameters needed by the class. We made good use of the
  /// deal.ii SwissArmyKnife library. The parameters will be read from a file if
  /// it is existent or a file will be created. The class need a controller for
  /// the GMRES solver, quadrature rules, resolution strategy (direct or fma).
  virtual void
  declare_parameters(ParameterHandler &prm) override;

  /// We declare the parameters needed by the class. We made good use of the
  /// deal.ii SwissArmyKnife library.
  virtual void
  parse_parameters(ParameterHandler &prm) override;

  /// This function computes the free coefficients appearing  in the
  /// hypersingular BIE.
  void
  compute_hypersingular_free_coeffs();

  /// This function computes the fraction of solid angles seen by our domain. We
  /// use the Double Layer Operator (through the Neumann matrix) to determine
  /// it.
  void
  compute_alpha();

  /// This function computes the free coefficients for the Screened Poisson
  /// problem. The computation involves evaluating exp(-kappa/sqrt(3) * (x+y+z))
  /// and its normal derivative on the degrees of freedom.
  void
  compute_alpha(const double kappa);

  /// This function assembles the full distributed matrices needed by the direct
  /// method. We compute both the Double Layer Operator (Neumann matrix) and
  /// Single Layer Operator (Dirichlet matrix). Then we have to use dirichlet
  /// and neumann vector to assemble properly the system matrix and its right
  /// hand side. The real and the complex solve use it; the rows of each
  /// process are integrated in parallel with MultithreadInfo::n_threads().
  void
  assemble_system();

  void
  assemble_galerkin_system();

  /// With Solution method = FMA, the Galerkin single-layer operator is
  /// applied by GalerkinFMMOperator instead of the dense matrix, which is
  /// then never allocated. This sets it up: geometry, octree, near field of
  /// the operator and of the right-hand sides that the solve will need.
  void
  setup_galerkin_fmm(const Function<dim> *dirichlet_function,
                     const Function<dim> *exact_gradient);

  void
  initialize_calderon_dual_space();

  /// The next three methods are
  /// needed by the GMRES solver:
  /// the first provides result of
  /// the product of the system
  /// matrix (a combination of Neumann
  /// and Dirichlet matrices) by the
  /// vector src. The result is stored
  /// in the vector dst.
  /// Apply the current BEM operator collectively. The four-vector overload
  /// accepts separate real and imaginary inputs and outputs.
  void
  vmult(TrilinosWrappers::MPI::Vector       &dst,
        const TrilinosWrappers::MPI::Vector &src) const;

  void
  apply_single_layer(TrilinosWrappers::MPI::Vector       &dst,
                     const TrilinosWrappers::MPI::Vector &src) const;

  void
  apply_jump_term(TrilinosWrappers::MPI::Vector       &dst,
                  const TrilinosWrappers::MPI::Vector &src) const;
  /// Apply the current BEM operator collectively. The four-vector overload
  /// accepts separate real and imaginary inputs and outputs.
  void
  vmult(TrilinosWrappers::MPI::Vector       &dst,
        TrilinosWrappers::MPI::Vector       &dst_imag,
        const TrilinosWrappers::MPI::Vector &src,
        const TrilinosWrappers::MPI::Vector &src_imag) const;

  /// The second method computes the
  /// right hand side vector of the
  /// system.
  /// Form the boundary integral right hand side. The four-vector overload
  /// uses separate real and imaginary parts and the current Robin data.
  void
  compute_rhs(TrilinosWrappers::MPI::Vector       &dst,
              const TrilinosWrappers::MPI::Vector &src) const;

  void
  assemble_explicit_system(TrilinosWrappers::SparseMatrix &system_matrix) const;

  void
  assemble_exact_regularized_dirichlet_rhs(
    const Function<dim> &dirichlet_function);

  void
  assemble_exact_galerkin_dirichlet_rhs(
    const Function<dim> &dirichlet_function,
    const Function<dim> *exact_gradient = nullptr);

  /// The mixed problem in the symmetric Galerkin formulation: the flux on
  /// the Dirichlet part and the potential on the Neumann part, both in the
  /// continuous space of the scalar element, from the block system
  ///   [ V  -K ] [t]   [ (1/2 M + K) u_D - V g_N   ]
  ///   [ K'  W ] [u] = [ (1/2 M - K') g_N - W u_D ],
  /// tested on the Dirichlet and on the Neumann part, with K' the transpose
  /// of K. Dense matrices; the Laplace kernel.
  /// With two parts, the real and the imaginary part of a complex problem,
  /// one system for both: the operators act on each part, and the parts are
  /// coupled by the complex coefficient a/b of the Robin part
  /// (robin_matrix_diagonal and robin_matrix_diagonal_imag).
  void
  solve_galerkin_mixed(
    const std::vector<TrilinosWrappers::MPI::Vector *> &phi,
    const std::vector<TrilinosWrappers::MPI::Vector *> &dphi_dn,
    const std::vector<const Function<dim> *>           &potential,
    const std::vector<const Function<dim> *>           &gradient);
  /// Form the boundary integral right hand side. The four-vector overload
  /// uses separate real and imaginary parts and the current Robin data.
  void
  compute_rhs(TrilinosWrappers::MPI::Vector       &dst,
              TrilinosWrappers::MPI::Vector       &dst_imag,
              const TrilinosWrappers::MPI::Vector &src,
              const TrilinosWrappers::MPI::Vector &src_imag) const;

  /// The third method computes the
  /// product between the solution vector
  /// and the (fully populated) sytstem
  /// matrix.

  /// This function assembles in parallel the band preconditioner to be used in
  /// the direct resolution method.
  void
  assemble_preconditioner();

  /// Set up the collocation matrices through the FMM: the regular rule of
  /// the cells as its sources, and the rows of assemble_system() on the
  /// cells near each support point as its corrections.
  void
  setup_collocation_fmm();

  /// The truncation order of the multipole method on the current mesh
  /// (BEMFMA::truncation_order(diameter, cell_size, degree)): the diameter
  /// of the bounding box of the surface, the mean size of its cells
  /// (surface measure over their number, to the power 1/(dim-1)) and the
  /// degree of the element. Printed with the quantities it comes from.
  unsigned int
  fmm_truncation_order() const;

  /// The preconditioner of the collocation system through the FMM, the
  /// ILU (or AMG) of the system on the near band, assembled as by
  /// assemble_preconditioner().
  TrilinosWrappers::PreconditionBase &
  assemble_fmm_preconditioner();

  /// Build the preconditioner for the two-block real representation of the
  /// complex system, using the current boundary masks and Robin coefficients.
  void
  assemble_preconditioner_complex();

  /// Factorize the matrix of the complex collocation system, constraints
  /// included, for Linear solver = LU. The factors of the previous solve
  /// are kept if the integral matrices, the types of the nodes, the Robin
  /// coefficients and the constraints are the same. Collective.
  void
  factorize_complex_system();

  /// Factorize the complex matrix of the mixed Galerkin problem, dense, for
  /// Linear solver = LU: the unknowns are the flux where kind is 0 and the
  /// potential where it is 1, one for all indices with the same master; the
  /// other rows are those of the identity. The matrix is that of the
  /// operators mixed_*, of the sign of K, and of the coefficients a/b of the
  /// Robin part, whose flux -(a/b) u is eliminated. Collective.
  void
  factorize_mixed_system(const std::vector<char>                    &kind,
                         const std::vector<types::global_dof_index> &master,
                         const std::vector<char>                    &robin,
                         const Vector<double>       &robin_coefficient,
                         const Vector<double>       &robin_coefficient_imag,
                         const SparseMatrix<double> &mass,
                         const IndexSet             &owned,
                         const double                k_sign);

  /// The preconditioner of the complex collocation system through the FMM:
  /// the near band of the system, complex Robin coefficients and constraints
  /// included, factorized on every process. Kept as the factors of
  /// factorize_complex_system(). Collective.
  void
  assemble_fmm_preconditioner_complex();

  /// Preconditioner = TwoLevel, for the complex collocation system through
  /// the FMM: the dense LU of the system on the vertices of the cells, with
  /// the interpolation and the diagonal for the other nodes. All nodes are
  /// coarse where the Robin coefficient is large on the cell (Two-level
  /// Robin threshold), and so are the constrained ones. Kept as the factors
  /// of factorize_complex_system(). Collective.
  void
  assemble_two_level_preconditioner();

  /// Preconditioner = BlockLowRank, for the complex collocation system
  /// through the FMM: the LU factorization of the whole system in blocks of
  /// low rank, with the error of Block low-rank tolerance. Kept as the
  /// factors of factorize_complex_system(). Collective.
  void
  assemble_block_low_rank_preconditioner();

  /// Whether the complex systems are those of solve_complex_solutions().
  bool
  solves_simultaneously() const;

  /// Add to complex_solutions a problem with the current types of the nodes,
  /// Robin coefficients and known terms, and the arguments of solve().
  /// Collective.
  void
  add_complex_solution(const TrilinosWrappers::MPI::Vector &phi,
                       const TrilinosWrappers::MPI::Vector &phi_imag,
                       const TrilinosWrappers::MPI::Vector &dphi_dn,
                       const TrilinosWrappers::MPI::Vector &dphi_dn_imag,
                       const TrilinosWrappers::MPI::Vector &tmp_rhs,
                       const TrilinosWrappers::MPI::Vector &tmp_rhs_imag);

  /// Solve all problems of complex_solutions with BlockGCR and the block
  /// low-rank factors. Collective.
  void
  solve_complex_solutions();

  /// A function for the own rows of the complex collocation system with some
  /// indices, one after the other, from the FMM operator, with fewer
  /// quadrature points far from them: for a preconditioner. This one is
  /// collective, the function is not.
  BlockLowRankLU::RowsFunction
  complex_system_rows() const;

  /// What the complex collocation matrix takes from the own rows besides the
  /// integral matrices: the types of the nodes, the Robin coefficients and
  /// the constraints, those of the real part (the imaginary part has the
  /// same, but for the inhomogeneities).
  std::vector<double>
  complex_system_data() const;

  /// Return the AMG preconditioner if it is the configured one, else the ILU,
  /// as assemble_preconditioner() builds them. Set complex=true for
  /// the complex-system preconditioner. The returned object is owned by this
  /// problem and must have been initialized before use.
  TrilinosWrappers::PreconditionBase &
  get_preconditioner(bool complex)
  {
    if (preconditioner_type == "AMG")
      {
        return complex ? preconditioner_complex_amg : preconditioner_amg;
      }
    return complex ? preconditioner_complex : preconditioner;
  }

  /// This is the function that guides the execution of the BEM problem.
  /// Depending on the resolution stategy we go whether for the direct or fma
  /// strategy.
  /// Solve the prepared system and recover potential and normal derivative.
  /// The overload with imaginary vectors uses two real blocks. Integral
  /// operators and boundary/Robin data must already be initialized.
  void
  solve_system(TrilinosWrappers::MPI::Vector       &phi,
               TrilinosWrappers::MPI::Vector       &dphi_dn,
               const TrilinosWrappers::MPI::Vector &tmp_rhs);
  /// Solve the prepared system and recover potential and normal derivative.
  /// The overload with imaginary vectors uses two real blocks. Integral
  /// operators and boundary/Robin data must already be initialized.
  void
  solve_system(TrilinosWrappers::MPI::Vector       &phi,
               TrilinosWrappers::MPI::Vector       &phi_imag,
               TrilinosWrappers::MPI::Vector       &dphi_dn,
               TrilinosWrappers::MPI::Vector       &dphi_dn_imag,
               const TrilinosWrappers::MPI::Vector &tmp_rhs,
               const TrilinosWrappers::MPI::Vector &tmp_rhs_imag);


  void
  output_results(const std::string);

  /// We have parallelised the computation of the surface gradients. We need a
  /// solution vector that has also ghost cells. for this reason we made use of
  /// a ghosted IndexSet that we have computed in the reinit function. After
  /// this we simply make use of deal.ii and its TrilinosWrappers to built and
  /// solve a mass matrix system.
  void
  compute_surface_gradients(const TrilinosWrappers::MPI::Vector &tmp_rhs);

  /// We have parallelised the computation of gradients. We need a
  /// solution vector that has also ghost cells. for this reason we made use of
  /// a ghosted IndexSet that we have computed in the reinit function. After
  /// this we simply make use of deal.ii and its TrilinosWrappers to built and
  /// solve a mass matrix system. We want the gradients to be continuos so we
  /// need  to make good use of both surface gradients and the normal
  /// derivative.
  /** Energy norm of the flux error, sqrt of the double integral of the
   * single-layer kernel against e(x) e(y) with e = lambda - lambda_h. This is
   * the norm in which the Galerkin method for the first-kind equation is
   * quasi-optimal; the L2 norm is not, so on a graded mesh the ratio of the L2
   * error to the best L2 projection is not a diagnostic of the method.
   *
   * Costs one pass over all panel pairs, so it is gated by a parameter.
   */
  double
  compute_energy_norm_error(const TrilinosWrappers::MPI::Vector &dphi_dn,
                            const Function<dim> &exact_gradient) const;

  void
  compute_gradients(const TrilinosWrappers::MPI::Vector &phi,
                    const TrilinosWrappers::MPI::Vector &dphi_dn);


  /// We compute the potential gradients also in an alternative way.
  /// Here we make use of the hypersingular integrals computed with the
  /// SingularKernelIntegral class
  /// Compute hypersingular gradients in 3D. The unsupported 2D case throws
  /// ExcNotImplemented in both Debug and Release before accessing vectors.
  void
  compute_gradients_hypersingular(const TrilinosWrappers::MPI::Vector &phi,
                                  const TrilinosWrappers::MPI::Vector &dphi_dn);

  /// Recover the gradient in weak form: the tangential part comes from
  /// integrating by parts on each cell the analytical trace, so the trace is
  /// never differentiated; it is projected alone, with the curvature term,
  /// and the full field is the L2 projection of that part plus the flux
  /// times the normal.
  void
  compute_gradients_weak(const TrilinosWrappers::MPI::Vector &dphi_dn,
                         const Function<dim>                 &analytic_phi);

  /// Recover the gradient from the Galerkin form of its boundary integral
  /// representation, the route that leads to the hypersingular equation. On
  /// the boundary the representation gives
  ///     grad u = grad_S (2 sigma (V lambda - K phi)) + 2 sigma (K' lambda + W
  ///     phi) n,
  /// with sigma the orientation of the mesh normals relative to the outward
  /// normal of the domain. The tangential part is tested with the vector
  /// space and integrated by parts on each cell, edges included, so neither
  /// the trace nor the potentials are differentiated; W is taken in Maue's
  /// form, with the edge terms that discontinuous test functions leave. Only
  /// the tangential gradient of the trace enters, through n x grad phi; the
  /// normal component of trace_gradient is used for diagnostics alone.
  void
  compute_gradients_hypersingular_weak(
    const TrilinosWrappers::MPI::Vector &dphi_dn,
    const Function<dim>                 &analytic_phi,
    const Function<dim>                 &trace_gradient);

  /// We have parallelised the computation of the L2 projection of the normal
  /// vector. We need a solution vector that has also ghost cells. for this
  /// reason we made use of a ghosted IndexSet that we have computed in the
  /// reinit function. After this we simply make use of deal.ii and its
  /// TrilinosWrappers to built and solve a mass matrix system. In this function
  /// we don't need any vector with ghost cells.
  void
  compute_normals();

  /// this method is needed to
  /// separate Dirichlet dofs from
  /// Neumann nodes.
  void
  compute_dirichlet_and_neumann_dofs_vectors();

  /// in the imported mesh, the nodes on the
  /// domain edges are doubled: this routine
  /// creates a std::vector of std::set which
  /// allows to relate each node to their
  /// double(s). Since the geometry is shared among
  /// all processors we can let every processors to compute_normals
  /// the overall double nodes set.
  void
  compute_double_nodes_set();

  void
  compute_reordering_vectors();

  void
  adaptive_refinement(const TrilinosWrappers::MPI::Vector &error_vector);

  // the components are activated one at a time
  /// Return the number of real storage components, including imaginary parts.
  unsigned int
  n_phi_components() const
  {
    return n_components;
  }

  /// Grow component storage; shrinking is unsupported. Call before reinit()
  /// to initialize distributed gradient vectors for the new components.
  void
  set_n_phi_components(unsigned int n_components)
  {
    assert(this->n_components <= n_components);
    if (this->n_components != n_components)
      {
        vector_gradients_solutions.resize(n_components);
        vector_surface_gradients_solutions.resize(n_components);

        this->n_components = n_components;
      }
  }

  /// Return the zero-based active real storage component.
  unsigned int
  get_current_phi_component() const
  {
    return current_component;
  }

  /// Select a component smaller than n_phi_components(). This selects gradient
  /// storage; it does not resize or assemble the problem.
  void
  set_current_phi_component(unsigned int component)
  {
    assert(component < n_components);
    current_component = component;
  }

  // accessors to wrap the solution Vectors; non-const&, open borders
  /// Return mutable gradient storage for the active component, or for the
  /// explicit component index. The reference remains valid until storage is
  /// resized.
  TrilinosWrappers::MPI::Vector &
  get_vector_gradients_solution()
  {
    return vector_gradients_solutions[current_component];
  }

  /// Return mutable tangential-gradient storage for the active component, or
  /// for the explicit component index. Resizing storage invalidates references.
  TrilinosWrappers::MPI::Vector &
  get_vector_surface_gradients_solution()
  {
    return vector_surface_gradients_solutions[current_component];
  }

  // component selection
  /// Return mutable gradient storage for the active component, or for the
  /// explicit component index. The reference remains valid until storage is
  /// resized.
  TrilinosWrappers::MPI::Vector &
  get_vector_gradients_solution(unsigned int component)
  {
    assert(component < n_components);
    return vector_gradients_solutions[component];
  }

  /// Return mutable tangential-gradient storage for the active component, or
  /// for the explicit component index. Resizing storage invalidates references.
  TrilinosWrappers::MPI::Vector &
  get_vector_surface_gradients_solution(unsigned int component)
  {
    assert(component < n_components);
    return vector_surface_gradients_solutions[component];
  }

  /// Collect the assembled real operator into a dense N-by-N matrix on each
  /// participating rank, including boundary masks, alpha and Robin terms.
  /// Requires direct matrices; this diagnostic incurs quadratic memory per rank
  /// and does not apply the constrained-operator row replacement.
  FullMatrix<double>
  get_system_matrix() const
  {
    Vector<double> localized_dirichlet_nodes(dirichlet_nodes);
    Vector<double> localized_neumann_nodes(neumann_nodes);
    Vector<double> localized_robin_nodes(robin_nodes);
    Vector<double> localized_alpha(alpha);
    Vector<double> localized_robin_matrix_diagonal(robin_matrix_diagonal);

    SparsityPattern spattern(dh.n_dofs(), dh.n_dofs(), dh.n_dofs());
    for (unsigned int i = 0; i < dh.n_dofs(); ++i)
      {
        for (unsigned int j = 0; j < dh.n_dofs(); ++j)
          {
            spattern.add(i, j);
          }
      }
    spattern.compress();

    SparseMatrix<double> localized_dirichlet_matrix(spattern);
    localized_dirichlet_matrix.copy_from(dirichlet_matrix);
    SparseMatrix<double> localized_neumann_matrix(spattern);
    localized_neumann_matrix.copy_from(neumann_matrix);

    FullMatrix<double> ret(dh.n_dofs(), dh.n_dofs());

    for (unsigned int i = 0; i < dh.n_dofs(); ++i)
      {
        for (unsigned int j = 0; j < dh.n_dofs(); ++j)
          {
            if (localized_dirichlet_nodes(j))
              {
                ret.set(i, j, localized_neumann_matrix(i, j));
                if (i == j)
                  {
                    ret.add(i, j, localized_alpha(i));
                  }
              }
            else if (localized_neumann_nodes(j))
              {
                ret.set(i, j, -localized_dirichlet_matrix(i, j));
              }
            else
              {
                ret.set(i, j, localized_neumann_matrix(i, j));
                ret.add(i,
                        j,
                        localized_dirichlet_matrix(i, j) *
                          localized_robin_matrix_diagonal(j));
                if (i == j)
                  {
                    ret.add(i, j, localized_alpha(i));
                  }
              }
          }
      }

    return ret;
  }

  /// Collect the assembled complex operator as a dense 2N-by-2N real matrix,
  /// ordered real then imaginary, on every participating rank. Requires direct
  /// matrices and current Robin data; constraint rows are not replaced here.
  FullMatrix<double>
  get_system_matrix_complex() const
  {
    Vector<double> localized_dirichlet_nodes(dirichlet_nodes);
    Vector<double> localized_neumann_nodes(neumann_nodes);
    Vector<double> localized_robin_nodes(robin_nodes);
    Vector<double> localized_alpha(alpha);
    Vector<double> localized_robin_matrix_diagonal(robin_matrix_diagonal);
    Vector<double> localized_robin_matrix_diagonal_imag(
      robin_matrix_diagonal_imag);

    SparsityPattern spattern(dh.n_dofs(), dh.n_dofs(), dh.n_dofs());
    for (unsigned int i = 0; i < dh.n_dofs(); ++i)
      {
        for (unsigned int j = 0; j < dh.n_dofs(); ++j)
          {
            spattern.add(i, j);
          }
      }
    spattern.compress();

    SparseMatrix<double> localized_dirichlet_matrix(spattern);
    localized_dirichlet_matrix.copy_from(dirichlet_matrix);
    SparseMatrix<double> localized_neumann_matrix(spattern);
    localized_neumann_matrix.copy_from(neumann_matrix);

    FullMatrix<double> ret(2 * dh.n_dofs(), 2 * dh.n_dofs());

    for (unsigned int i = 0; i < dh.n_dofs(); ++i)
      {
        for (unsigned int j = 0; j < dh.n_dofs(); ++j)
          {
            if (localized_dirichlet_nodes(j))
              {
                ret.set(i, j, localized_neumann_matrix(i, j));
                ret.set(i + dh.n_dofs(),
                        j + dh.n_dofs(),
                        localized_neumann_matrix(i, j));
                if (i == j)
                  {
                    ret.add(i, j, localized_alpha(i));
                    ret.add(i + dh.n_dofs(),
                            j + dh.n_dofs(),
                            localized_alpha(i));
                  }
              }
            else if (localized_neumann_nodes(j))
              {
                ret.set(i, j, -localized_dirichlet_matrix(i, j));
                ret.set(i + dh.n_dofs(),
                        j + dh.n_dofs(),
                        -localized_dirichlet_matrix(i, j));
              }
            else
              {
                ret.set(i, j, localized_neumann_matrix(i, j));
                ret.set(i + dh.n_dofs(),
                        j + dh.n_dofs(),
                        localized_neumann_matrix(i, j));

                // in the diagonal blocks, it's just the real part of the robin
                // datastructs
                ret.add(i,
                        j,
                        localized_dirichlet_matrix(i, j) *
                          localized_robin_matrix_diagonal(j));
                ret.add(i + dh.n_dofs(),
                        j + dh.n_dofs(),
                        localized_dirichlet_matrix(i, j) *
                          localized_robin_matrix_diagonal(j));
                // but the in the other quadrants, it's the imaginary part with
                // flipping of the sign
                ret.add(i,
                        j + dh.n_dofs(),
                        -localized_dirichlet_matrix(i, j) *
                          localized_robin_matrix_diagonal_imag(j));
                ret.add(i + dh.n_dofs(),
                        j,
                        localized_dirichlet_matrix(i, j) *
                          localized_robin_matrix_diagonal_imag(j));

                if (i == j)
                  {
                    ret.add(i, j, localized_alpha(i));
                    ret.add(i + dh.n_dofs(),
                            j + dh.n_dofs(),
                            localized_alpha(i));
                  }
              }
          }
      }

    return ret;
  }

  unsigned int              n_components;
  unsigned int              current_component;
  ConditionalOStream        pcout;
  ComputationalDomain<dim> &comp_dom;

  std::string  scalar_fe_type, vector_fe_type;
  unsigned int scalar_fe_order, vector_fe_order;

  std::unique_ptr<FiniteElement<dim - 1, dim>> fe;
  std::unique_ptr<FiniteElement<dim - 1, dim>> gradient_fe;
  std::unique_ptr<FiniteElement<dim - 1, dim>> calderon_fe;
  DoFHandler<dim - 1, dim>                     dh;
  DoFHandler<dim - 1, dim>                     gradient_dh;
  DoFHandler<dim - 1, dim>                     calderon_dh;


  double refinement_threshold, coarsening_threshold;

  /// An Eulerian Mapping is created to deal
  /// with the free surface and boat mesh
  /// deformation
  Vector<double>                         map_vector;
  std::shared_ptr<Mapping<dim - 1, dim>> mapping;
  unsigned int                           mapping_degree;

  /// Integrate over the exact geometry: the mapping is an
  /// ExactGeometry::ProjectedMapping of degree mapping_degree, whose
  /// projectors come from the CAD surfaces of the domain or from the
  /// analytic manifolds attached to the triangulation.
  bool        exact_geometry = false;
  std::string exact_geometry_source;
  std::string exact_geometry_map             = "projection";
  std::string mixed_galerkin_preconditioner  = "diagonal";
  std::string mixed_galerkin_dirichlet_datum = "projection";
  /// The space of the flux (continuous on each part, or edges: broken at the
  /// sharp edges), and the angle, in degrees, beyond which an edge is sharp.
  std::string mixed_galerkin_flux_space      = "continuous";
  double      mixed_galerkin_flux_edge_angle = 30.;
  /// Error indicators of the mixed Galerkin problem for adaptive
  /// refinement (none, jumps, exact), the fraction of their sum that the
  /// marked cells carry, and their values on the active cells after a
  /// solve, eta_T^2, which adaptive_refinement() uses and clears.
  std::string    mixed_galerkin_error_indicator     = "none";
  double         mixed_galerkin_refinement_fraction = 0.5;
  std::string    mixed_galerkin_indicator_norm      = "energy";
  double         mixed_galerkin_solver_reduction    = 1e-12;
  Vector<double> mixed_indicators;

  /// Keep the exact near-field blocks of the multipole method of the mixed
  /// problem from one solve to the next, for adaptive refinement: the pairs
  /// of cells that were not refined keep their blocks (the Driver sets it
  /// without global refinement).
  bool                                        reuse_near_field = false;
  GalerkinCalderonFMMOperator::NearFieldCache near_field_cache;
  /// The operators of the mixed problem, V, K and W as dense matrices or
  /// through the multipole method, kept for the next component on the same
  /// mesh (galerkin_reuse_operators, from reset_matrix false) and freed
  /// after the last component and by reinit(); mixed_operators_size is the
  /// number of indices they were built for, zero when there are none.
  TrilinosWrappers::SparseMatrix mixed_single_layer, mixed_double_layer,
    mixed_hypersingular;
  /// With the Helmholtz kernel, the operators above are the real parts and
  /// these the imaginary parts.
  TrilinosWrappers::SparseMatrix mixed_single_layer_imag,
    mixed_double_layer_imag, mixed_hypersingular_imag;
  std::unique_ptr<GalerkinCalderonFMMOperator> mixed_calderon;
  types::global_dof_index                      mixed_operators_size     = 0;
  bool                                         galerkin_reuse_operators = false;
  /// With reuse_near_field, the discrete traces of the last solve on its
  /// cells, the flux on the Dirichlet cells and the potential on the
  /// Neumann cells, by level and index, and the degree of the element: the
  /// next solve on a refined mesh starts GMRES from them.
  std::map<std::array<int, 2>, std::vector<double>> transfer_values;
  unsigned int                                      transfer_degree = 0;
  /// The element, the mapping and the rules the cache was filled with.
  std::vector<double> near_field_signature;
  /// Degree of the polynomial interpolation of the exact geometry, a
  /// MappingQCache filled by ExactGeometry::interpolate_exact_geometry, or
  /// zero for the lowest degree that meets the tolerance; zero degree and
  /// zero tolerance project every point.
  unsigned int exact_geometry_degree = 0;
  /// The degree of the interpolated exact geometry in use, as chosen.
  unsigned int geometry_degree_in_use   = 0;
  double       exact_geometry_tolerance = 1e-10;
  /// Nodal normals of the collocation data and constraints: the L2
  /// projection of the normals of the mapping (projection), or the
  /// normals of the mapping at the nodes, averaged over the cells that
  /// share a node (interpolation), which on a curved exact geometry are
  /// the normals of the surface.
  std::string nodal_normals = "projection";
  /// The mixed Galerkin problem with the boundary data and the errors taken
  /// at the points of the exact surface that correspond to the points of the
  /// mesh, as for data given on a CAD model, while kernel, normals and
  /// surface elements are those of the mesh.
  bool boundary_data_on_exact_surface = false;
  bool interpolate_exact_geometry     = false;
  std::shared_ptr<ExactGeometry::ProjectedMapping<dim - 1, dim>> exact_mapping;
  std::shared_ptr<MappingQCache<dim - 1, dim>> exact_mapping_cache;
  /// The interpolation of the previous reinit(), kept alive until the next
  /// one: objects built in reinit(), such as the FMA, observe the mapping
  /// and are rebound to the new one only after it is made.
  std::shared_ptr<MappingQCache<dim - 1, dim>> retired_mapping_cache;
  std::vector<std::unique_ptr<ExactGeometry::Projector<dim - 1, dim>>>
    exact_projectors;
  std::unique_ptr<ExactGeometry::ProjectorCollection<dim - 1, dim>>
    exact_projector_collection;

  /// The mapping onto the exact geometry, with the projectors.
  std::shared_ptr<Mapping<dim - 1, dim>>
                 make_exact_geometry_mapping();
  Vector<double> map_points;

  /// these are the std::vectors of std::sets
  /// containing informations on multiple
  /// nodes on the edges: one vector is
  /// created for the points associated with
  /// the degrees of freedom of the potential
  /// function, and one is created for the
  /// points associated with the degrees of
  /// freedom of its gradient (a vector field)
  std::vector<std::set<types::global_dof_index>> double_nodes_set;
  std::vector<std::set<types::global_dof_index>> gradient_double_nodes_set;

  std::shared_ptr<Quadrature<dim - 1>> quadrature;
  unsigned int                         quadrature_order;

  /// the number of standard quadrature points
  /// and singular kernel quadrature to be
  /// used
  unsigned int singular_quadrature_order;
  unsigned int galerkin_quadrature_order;
  unsigned int galerkin_singular_quadrature_order;
  unsigned int galerkin_folded_singular_quadrature_order   = 0;
  unsigned int galerkin_material_singular_quadrature_order = 0;
  unsigned int galerkin_skewed_singular_quadrature_order   = 0;
  double       galerkin_skewed_minimum_angle               = 30.;
  bool         galerkin_singular_adaptation                = false;
  double       galerkin_singular_adaptation_ratio          = 0.3;
  unsigned int galerkin_kinked_singular_quadrature_order   = 0;
  double       galerkin_kinked_minimum_angle               = 60.;
  double       galerkin_kinked_distance_ratio              = 0.;
  /// Mixed Galerkin relaxed products below.
  double                       mixed_galerkin_relaxation = 0.;
  std::set<types::material_id> galerkin_singular_quadrature_material_ids;
  unsigned int                 galerkin_duffy_outer_subdivisions;
  double                       galerkin_near_singular_distance_ratio;
  unsigned int                 galerkin_near_singular_maximum_depth;
  unsigned int                 galerkin_near_singular_quadrature_order;
  std::string                  galerkin_singular_quadrature;
  unsigned int                 quasi_singular_neumann_quadrature_order;
  unsigned int                 quasi_singular_dirichlet_quadrature_order;
  bool                         adaptive_quadrature;
  double                       adaptive_quadrature_relative_tolerance;
  double                       adaptive_quadrature_absolute_tolerance;
  unsigned int                 adaptive_quadrature_max_order;
  double                       adaptive_quadrature_order_growth;
  double                       quasi_singular_distance_ratio;
  bool                         near_singular_subdivision;
  double                       near_singular_subdivision_ratio;
  unsigned int                 near_singular_subdivision_max_levels;


  TrilinosWrappers::SparsityPattern full_sparsity_pattern;
  TrilinosWrappers::SparsityPattern calderon_sparsity_pattern;
  TrilinosWrappers::SparseMatrix    neumann_matrix;
  TrilinosWrappers::SparseMatrix    dirichlet_matrix;
  /// The imaginary parts of the collocation matrices of Kernel type =
  /// helmholtz, whose real parts are neumann_matrix and dirichlet_matrix.
  TrilinosWrappers::SparseMatrix neumann_matrix_imag, dirichlet_matrix_imag;
  // handles robin conditions such as
  // coeffs[i, 0] * phi + coeffs[i, 1] * dphi_dn = coeffs[i, 2]
  TrilinosWrappers::MPI::Vector robin_matrix_diagonal,
    robin_matrix_diagonal_imag;
  TrilinosWrappers::MPI::Vector robin_rhs, robin_rhs_imag;

  TrilinosWrappers::SparseMatrix jump_matrix;
  TrilinosWrappers::SparseMatrix calderon_hypersingular_matrix;
  TrilinosWrappers::SparseMatrix calderon_mass_matrix;

  std::vector<TrilinosWrappers::MPI::Vector> laplace_patch_normal_components;
  std::vector<TrilinosWrappers::MPI::Vector>
       laplace_patch_correction_coefficients;
  bool laplace_patch_correction_initialized;

  TrilinosWrappers::MPI::Vector system_rhs;
  TrilinosWrappers::MPI::Vector exact_regularized_dirichlet_rhs;


  TrilinosWrappers::MPI::Vector sol, sol_imag;
  TrilinosWrappers::MPI::Vector alpha;
  /// an alternatively computed alpha vector (obtained with geometric
  /// computations)
  TrilinosWrappers::MPI::Vector hyp_alpha;
  /// The jump coefficient of the collocation for the kernels other than
  /// Laplace's: minus the row sums of the double layer of the Laplace
  /// kernel, integrated with the rules of the assembly or of the multipole
  /// method (integrate_collocation_rows()). The geometric one leaves the
  /// error of the rules on a constant, which the equation of the first kind
  /// on the Dirichlet part amplifies as the mesh is refined.
  TrilinosWrappers::MPI::Vector laplace_alpha;
  /// a set of distributed vectors which contain all the entries of the
  /// C_ij tensor appearing in the hypersingular BIE
  std::vector<TrilinosWrappers::MPI::Vector> C_ij;
  /// a set of distributed vectors which contain all the entries of the
  /// b_i vector appearing in the hypersingular BIE
  std::vector<TrilinosWrappers::MPI::Vector> b_i;

  TrilinosWrappers::MPI::BlockVector sol_blocked, system_rhs_blocked;

  mutable TrilinosWrappers::MPI::Vector serv_phi, serv_phi_imag;
  mutable TrilinosWrappers::MPI::Vector serv_dphi_dn, serv_dphi_dn_imag;
  mutable TrilinosWrappers::MPI::Vector serv_phi_robin, serv_phi_robin_imag;

  AffineConstraints<double> constraints, constraints_imag;

  std::string   preconditioner_type;
  std::string   mapping_type;
  std::string   solution_method;
  SolverControl solver_control;

  TrilinosWrappers::PreconditionILU preconditioner, preconditioner_complex;
  TrilinosWrappers::PreconditionAMG preconditioner_amg,
    preconditioner_complex_amg;
  TrilinosWrappers::SparsityPattern preconditioner_sparsity_pattern,
    preconditioner_complex_sparsity_pattern;

  double calderon_stabilization;
  double calderon_dual_bubble_scaling;

  /// compute the energy norm of the flux error after the solve; costs one
  /// extra pass over all panel pairs, so it is off by default
  bool        compute_energy_norm;
  std::string gradient_recovery;
  double      galerkin_far_field_tolerance;
  /// Assemble the single layer and the double-layer right-hand side in one
  /// pass over the panel pairs, sharing their quadrature.
  bool galerkin_fused_rhs;
  /// Evaluate the near-field rules from the reconstructed cell geometry
  /// instead of FEValues.
  bool galerkin_light_geometry;
  /// Set by solve() while assemble_system() runs, so that the Galerkin
  /// assembly can build the right-hand side together with the matrix; and
  /// whether it did.
  const Function<dim> *galerkin_fused_dirichlet_function = nullptr;
  bool                 galerkin_rhs_from_fused_assembly  = false;

  IndexSet                                          calderon_cpu_set;
  AffineConstraints<double>                         calderon_constraints;
  std::vector<std::vector<types::global_dof_index>> calderon_dual_cell_vertices;
  std::vector<unsigned int> calderon_dual_vertex_valence;
  std::vector<double>       calderon_dual_cell_areas;

  std::string linear_solver;

  std::string mumps_ordering;

  std::string boundary_integral_formulation;


  std::string kernel_type;

  std::string dirichlet_rhs_treatment;

  double screened_kappa;

  /// The wavenumber k of Kernel type = helmholtz.
  double helmholtz_wavenumber = 1.;

  /// Screening parameter passed to the Galerkin panel-pair integrators:
  /// kappa for the screened kernel, zero for the Laplace kernel.
  double
  galerkin_screening() const
  {
    return kernel_type == "screened" ? screened_kappa : 0.0;
  }


  bool enforce_laplace_linear_patch;


  types::global_dof_index        preconditioner_band;
  TrilinosWrappers::SparseMatrix band_system, band_system_complex;
  bool is_preconditioner_initialized, is_preconditioner_complex_initialized;

  bool continuos_gradient;

  MPI_Comm     mpi_communicator;
  unsigned int n_mpi_processes;
  unsigned int this_mpi_process;

  /// the following vector is needed to
  /// treat Dirichlet nodes.
  /// Each component
  /// is null if it corresponds
  /// to a Dirichlet node, and zero if
  /// it corresponds to a Neumann node.
  TrilinosWrappers::MPI::Vector dirichlet_nodes;
  /// The vector has instead null
  /// entries for Dirichlet nodes, and ones
  /// for Neumann nodes
  TrilinosWrappers::MPI::Vector neumann_nodes;
  TrilinosWrappers::MPI::Vector robin_nodes;
  TrilinosWrappers::MPI::Vector dirichlet_flags;
  TrilinosWrappers::MPI::Vector neumann_flags;
  TrilinosWrappers::MPI::Vector robin_flags;

  /// The IndexSet for the problem without considering any ghost element for the
  /// scalar FE
  IndexSet this_cpu_set; //, this_cpu_set_complex;
  /// The IndexSet for the problem considering every ghost element for the
  /// scalar FE
  IndexSet ghosted_set;
  /// The IndexSet for the problem without considering any ghost element for the
  /// vector FE
  IndexSet vector_this_cpu_set;

  IndexSet constr_cpu_set;

  IndexSet edge_set;

  // vectorize to support multiple phi components
  std::vector<TrilinosWrappers::MPI::Vector> vector_gradients_solutions;
  std::vector<TrilinosWrappers::MPI::Vector> vector_surface_gradients_solutions;
  TrilinosWrappers::MPI::Vector              vector_normals_solution;
  /// Whether the normal component of the recovered gradient is meant to be
  /// the flux (Gradient recovery = weak). The gradient at a point is then
  /// also evaluated as the projected field with its normal component
  /// replaced by lambda_h, the normal being that of the mapped surface
  /// there: the representation of the curved normal field by the vector
  /// space no longer enters it.
  bool gradient_normal_from_flux = false;


  std::vector<types::global_dof_index> start_per_process;
  std::vector<types::global_dof_index> vector_start_per_process;
  TrilinosWrappers::SparsityPattern    vector_sparsity_pattern;
  AffineConstraints<double>            vector_constraints;

  std::vector<types::global_dof_index> original_to_sub_wise;
  std::vector<types::global_dof_index> sub_wise_to_original;
  std::vector<types::global_dof_index> vec_original_to_sub_wise;
  std::vector<types::global_dof_index> vec_sub_wise_to_original;

  bool can_determine_phi;

  BEMFMA<dim> fma;

  /// The collocation matrices through the FMM; set up only for the
  /// collocation with Solution method = FMA, in 3D.
  CollocationFMMOperator collocation_fmm;

  /// The cells of the collocation assembly, dense and near the FMM.
  CollocationPanels collocation_panels;

  /// Linear solver = LU of the complex problems, collocation and mixed
  /// Galerkin: the factors,
  /// whether they are in single precision, and what the matrix takes from
  /// each own row and column besides the integral matrices, to tell whether
  /// another component of the potential can use them.
  /// An additional term of the flux of the Robin nodes, for the complex
  /// problems in collocation; none by default. Set it after reinit().
  std::shared_ptr<RobinFluxOperator> robin_flux_operator;

  DenseComplexLU      dense_lu;
  bool                dense_lu_single_precision;
  std::vector<double> dense_lu_data;

  /// The preconditioners of the complex system through the FMM, of which one
  /// is in use, and the data it was built with, as dense_lu_data.
  NearFieldPreconditioner        near_field_preconditioner;
  TwoLevelPreconditioner         two_level_preconditioner;
  double                         two_level_robin_threshold;
  BlockLowRankLU                 block_low_rank_lu;
  BlockLowRankLU::AdditionalData block_low_rank_data;

  /// A complex problem to be solved with others.
  struct ComplexSolution
  {
    /// The data and, in the end, the solution.
    TrilinosWrappers::MPI::Vector phi, phi_imag, dphi_dn, dphi_dn_imag;
    /// On the own rows: the known potential, the known part of the flux, c/b
    /// on the Robin nodes, and the known terms of the constraints.
    std::vector<std::complex<double>> known_phi, known_dphi_dn, robin_term,
      inhomogeneity;
  };
  std::vector<ComplexSolution> complex_solutions;
  bool                         collect_solutions               = false;
  double                       block_solver_relative_tolerance = 0;
  /// What the matrix takes from the first one: complex_system_data(), a/b, and
  /// the constraints.
  std::vector<double>                          complex_solutions_data;
  std::array<TrilinosWrappers::MPI::Vector, 2> complex_solutions_robin_diagonal;
  AffineConstraints<double>                    complex_solutions_constraints;
  std::vector<double>                          fmm_preconditioner_data;

  /// The band of the collocation system on the near field of the FMM, for
  /// its preconditioner.
  TrilinosWrappers::SparseMatrix fmm_band_system;

  /// The Galerkin single-layer operator through the FMM; set up only for
  /// the Galerkin formulation with Solution method = FMA.
  std::unique_ptr<GalerkinFMMOperator> galerkin_fmm;

  /// The matrix from which the Galerkin preconditioners take their entries:
  /// the dense single layer, or its near field with the FMM.
  const TrilinosWrappers::SparseMatrix &
  galerkin_preconditioner_matrix() const
  {
    return galerkin_fmm ? galerkin_fmm->near_field_matrix() : dirichlet_matrix;
  }
};
#endif
