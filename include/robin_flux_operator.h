#ifndef robin_flux_operator_h
#define robin_flux_operator_h

#include <deal.II/lac/trilinos_vector.h>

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
