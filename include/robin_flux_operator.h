#ifndef robin_flux_operator_h
#define robin_flux_operator_h

#include <deal.II/base/index_set.h>

#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <complex>
#include <vector>

using namespace dealii;

/**
 * A linear operator T that adds a term to the flux of the Robin nodes of a
 * complex collocation problem:
 *
 *   dphi/dn = c/b - (a/b) phi + T phi.
 *
 * With it a boundary condition can have derivatives of the potential along
 * the boundary, as that of a free surface in a current. T must have non-zero
 * rows and columns only on Robin nodes. The program that uses the library
 * derives from this class and sets BEMProblem::robin_flux_operator.
 */
class RobinFluxOperator
{
public:
  virtual ~RobinFluxOperator() = default;

  /// Called before each solution, with the real and the imaginary part of
  /// a/b. Collective.
  virtual void
  set_robin_coefficient(const TrilinosWrappers::MPI::Vector &real,
                        const TrilinosWrappers::MPI::Vector &imaginary) = 0;

  /// flux += T phi. Collective.
  virtual void
  vmult_add(TrilinosWrappers::MPI::Vector       &flux,
            TrilinosWrappers::MPI::Vector       &flux_imag,
            const TrilinosWrappers::MPI::Vector &phi,
            const TrilinosWrappers::MPI::Vector &phi_imag) const = 0;

  /// The same for n_vectors functions, on arrays with their values at all
  /// degrees of freedom, whole on every process and side by side: that of the
  /// function v at the node i is at i * n_vectors + v. An operator that can
  /// apply itself to all of them at once should do it here. Collective.
  virtual void
  vmult_add(std::vector<std::complex<double>>       &flux,
            const std::vector<std::complex<double>> &phi,
            const unsigned int                       n_vectors,
            const IndexSet                          &owned_dofs,
            const MPI_Comm                           comm) const
  {
    TrilinosWrappers::MPI::Vector source(owned_dofs, comm), source_imag(source),
      result(source), result_imag(source);
    for (unsigned int v = 0; v < n_vectors; ++v)
      {
        for (const auto i : owned_dofs)
          {
            const std::complex<double> value =
              phi[std::size_t(i) * n_vectors + v];
            source(i)      = value.real();
            source_imag(i) = value.imag();
          }
        source.compress(VectorOperation::insert);
        source_imag.compress(VectorOperation::insert);
        result      = 0.;
        result_imag = 0.;
        vmult_add(result, result_imag, source, source_imag);
        const Vector<double> real(result), imaginary(result_imag);
        for (std::size_t i = 0; i < real.size(); ++i)
          flux[i * n_vectors + v] +=
            std::complex<double>(real[i], imaginary[i]);
      }
  }

  /// Added to c/b, the known term of the Robin condition of the components
  /// component and component + 1 (real and imaginary part). Collective.
  virtual void
  add_known_term(const unsigned int /*component*/,
                 TrilinosWrappers::MPI::Vector & /*real*/,
                 TrilinosWrappers::MPI::Vector & /*imaginary*/) const
  {}

  /// row -= T^T single_layer, for one row of the matrix of the single layer,
  /// of the size of all degrees of freedom. Not collective.
  virtual void
  subtract_transposed(
    std::vector<std::complex<double>>       &row,
    const std::vector<std::complex<double>> &single_layer) const = 0;

  /// The same for n_rows rows, one after the other in the two arrays: an
  /// operator that solves a linear system can do it for all of them at once.
  virtual void
  subtract_transposed(std::vector<std::complex<double>>       &rows,
                      const std::vector<std::complex<double>> &single_layers,
                      const unsigned int                       n_rows) const
  {
    const std::size_t                 n = rows.size() / n_rows;
    std::vector<std::complex<double>> row(n), single_layer(n);
    for (unsigned int r = 0; r < n_rows; ++r)
      {
        const std::size_t start = r * n;
        std::copy_n(rows.begin() + start, n, row.begin());
        std::copy_n(single_layers.begin() + start, n, single_layer.begin());
        subtract_transposed(row, single_layer);
        std::copy_n(row.begin(), n, rows.begin() + start);
      }
  }

  /// An estimate of |T phi| / |phi| for a phi that oscillates between nodes at
  /// the distance h. TwoLevelPreconditioner takes as coarse the nodes of the
  /// cells where it is large, as it does with a/b.
  virtual double
  size_estimate(const double h) const = 0;

  /// The numbers T depends on: the factors of a matrix are used again as long
  /// as they are the same.
  virtual std::vector<double>
  data() const = 0;
};

#endif
