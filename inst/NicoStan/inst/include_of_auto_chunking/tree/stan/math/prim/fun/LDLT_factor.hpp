#ifndef STAN_MATH_PRIM_FUN_LDLT_FACTOR_HPP
#define STAN_MATH_PRIM_FUN_LDLT_FACTOR_HPP

#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <memory>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/numbers_held_in_the_storage_made_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <limits>

namespace stan {
namespace math {
namespace internal {
template <typename M>
class ldlt_of_the_held_numbers;
}  // namespace internal
}  // namespace math
}  // namespace stan

namespace Eigen {
namespace internal {
//// (the traits of Eigen's own LDLT)
template <typename M>
struct traits<stan::math::internal::ldlt_of_the_held_numbers<M>> : traits<M> {
  typedef MatrixXpr XprKind;
  typedef SolverStorage StorageKind;
  typedef int StorageIndex;
  enum { Flags = 0 };
};
}  // namespace internal
}  // namespace Eigen
#endif

namespace stan {
namespace math {

#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {
//// (the place given the matrix's values, then handed on)
template <typename P, typename S>
inline P& ldlt_place_filled_with(P& place,
                                 const S& matrix) {
  place = matrix;
  return place;
}
//// (the transpositions as Eigen's in-place LDLT routine writes them)
struct ldlt_indices_written {
  typedef int StorageIndex;
  int* indices;
  Eigen::Index size;
  void setIdentity() {
    for (Eigen::Index i = 0; i < size; i++) {
      indices[i] = static_cast<int>(i);
    }
  }
  int& coeffRef(const Eigen::Index i) { return indices[i]; }
};

/**
 * The LDLT of a matrix: Eigen's own in-place routine (the one Eigen::LDLT::compute runs) and Eigen's own solve,
 * with the factor, the indices of the transpositions and the routine's work vector in blocks of the storage made
 * once when the matrix is held, else in its own storage.
 *
 * @tparam M type of the matrix
 */
template <typename M>
class ldlt_of_the_held_numbers
    : public Eigen::SolverBase<ldlt_of_the_held_numbers<M>> {
 public:
  typedef M MatrixType;
  typedef Eigen::SolverBase<ldlt_of_the_held_numbers> Base;
  friend class Eigen::SolverBase<ldlt_of_the_held_numbers>;

  EIGEN_GENERIC_PUBLIC_INTERFACE(ldlt_of_the_held_numbers)
  enum { UpLo = Eigen::Lower };
  typedef Eigen::Map<Eigen::Transpositions<-1, -1, int>> TranspositionType;
  typedef Eigen::internal::LDLT_Traits<Eigen::Map<M>, Eigen::Lower> Traits;

 private:
  bool held_;
  M own_matrix_;
  Eigen::Matrix<int, -1, 1> own_indices_;
  Eigen::Matrix<Scalar, -1, 1> own_temporary_;
  Eigen::Map<M> m_matrix;
  int* indices_;
  TranspositionType m_transpositions;
  Eigen::internal::SignMatrix m_sign;
  Eigen::ComputationInfo m_info;
  bool m_isInitialized;

 public:
  template <typename S>
  //// (held at every size whilst an evaluation runs, so its own storage is only made outside one; inside a chunk,
  ////  where no store with a give-back is given, a named stop)
  explicit ldlt_of_the_held_numbers(const S& matrix)
      // : held_(std::is_same<Scalar, double>::value && ::nico::auto_chunking::buffers_go_on_the_arena()),
      //// (cut LF1, dba69e16's design read GO 07:4x: inside a chunk the numbers take the store of the evaluation too,
      ////  which is valid when evaluation_runs() is false (Stan's arena before the chain workspace is made); the stop
      ////  below then stays only for a scalar that is not a double)
      : held_(std::is_same<Scalar, double>::value
              && (::nico::auto_chunking::buffers_go_on_the_arena()
                  || (::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::inside_a_chunk()))),
        own_matrix_(),
        own_indices_(),
        own_temporary_(),
        m_matrix((!held_ && ::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::inside_a_chunk())
                     ? (::nico::auto_chunking::never_run_unchunked("LDLT_factor (its factor inside a chunk)",
                                                                  static_cast<long>(matrix.rows() * matrix.cols())),
                        static_cast<Scalar*>(nullptr))
                     : place_of_held_numbers(own_matrix_, held_, matrix.rows(), matrix.cols()),
                 matrix.rows(),
                 matrix.cols()),
        indices_(place_of_held_integers(own_indices_, held_, matrix.rows())),
        m_transpositions(indices_, matrix.rows()),
        m_sign(Eigen::internal::ZeroSign),
        m_info(Eigen::Success),
        m_isInitialized(false) {
    m_matrix = matrix;
    Eigen::Map<Eigen::Matrix<Scalar, -1, 1>> temporary(
        place_of_held_numbers(own_temporary_, held_, matrix.rows(), 1),
        matrix.rows());
    ldlt_indices_written transpositions{indices_, matrix.rows()};
    m_info = Eigen::internal::ldlt_inplace<Eigen::Lower>::unblocked(m_matrix, transpositions, temporary, m_sign)
                 ? Eigen::Success
                 : Eigen::NumericalIssue;
    m_isInitialized = true;
  }

  //// (a copy holds the same blocks of the storage made once when held, else copies of its own storage)
  ldlt_of_the_held_numbers(const ldlt_of_the_held_numbers& other)
      : Base(),
        held_(other.held_),
        own_matrix_(other.held_ ? M() : M(other.own_matrix_)),
        own_indices_(other.held_ ? Eigen::Matrix<int, -1, 1>() : Eigen::Matrix<int, -1, 1>(other.own_indices_)),
        own_temporary_(),
        m_matrix(other.held_ ? const_cast<Scalar*>(other.m_matrix.data()) : own_matrix_.data(),
                 other.m_matrix.rows(),
                 other.m_matrix.cols()),
        indices_(other.held_ ? other.indices_ : own_indices_.data()),
        m_transpositions(indices_, other.m_matrix.rows()),
        m_sign(other.m_sign),
        m_info(other.m_info),
        m_isInitialized(other.m_isInitialized) {}
  ldlt_of_the_held_numbers& operator=(const ldlt_of_the_held_numbers&) = delete;

  inline Eigen::Index rows() const noexcept { return m_matrix.rows(); }
  inline Eigen::Index cols() const noexcept { return m_matrix.cols(); }

  /** \returns the internal LDLT decomposition matrix */
  inline const Eigen::Map<M>& matrixLDLT() const { return m_matrix; }

  /** \returns a view of the upper triangular matrix U */
  inline typename Traits::MatrixU matrixU() const { return Traits::getU(m_matrix); }

  /** \returns a view of the lower triangular matrix L */
  inline typename Traits::MatrixL matrixL() const { return Traits::getL(m_matrix); }

  /** \returns the permutation matrix P as a transposition sequence */
  inline const TranspositionType& transpositionsP() const { return m_transpositions; }

  /** \returns the coefficients of the diagonal matrix D */
  inline Eigen::Diagonal<const Eigen::Map<M>> vectorD() const { return m_matrix.diagonal(); }

  /** \returns true if the matrix is positive (semidefinite) */
  inline bool isPositive() const {
    return m_sign == Eigen::internal::PositiveSemiDef || m_sign == Eigen::internal::ZeroSign;
  }

  /** \returns true if the matrix is negative (semidefinite) */
  inline bool isNegative() const {
    return m_sign == Eigen::internal::NegativeSemiDef || m_sign == Eigen::internal::ZeroSign;
  }

  /** \returns Success if the decomposition succeeded, NumericalIssue if the matrix is not positive or negative
   *  semidefinite */
  inline Eigen::ComputationInfo info() const { return m_info; }

  /** Eigen's own in-place solve: bAndX = this->solve(bAndX) */
  template <typename Derived>
  bool solveInPlace(Eigen::MatrixBase<Derived>& bAndX) const {
    bAndX = this->solve(bAndX);
    return true;
  }

  template <typename RhsType, typename DstType>
  void _solve_impl(const RhsType& rhs, DstType& dst) const {
    _solve_impl_transposed<true>(rhs, dst);
  }

  //// (Eigen's own LDLT::_solve_impl_transposed, line for line)
  template <bool Conjugate, typename RhsType, typename DstType>
  void _solve_impl_transposed(const RhsType& rhs, DstType& dst) const {
    // dst = P b
    dst = m_transpositions * rhs;

    // dst = L^-1 (P b)
    matrixL().template conjugateIf<!Conjugate>().solveInPlace(dst);

    // dst = D^-1 (L^-1 P b), with the pseudo-inverse of D
    using std::abs;
    const typename Eigen::Diagonal<const Eigen::Map<M>>::RealReturnType vecD(vectorD());
    RealScalar tolerance = (std::numeric_limits<RealScalar>::min)();
    for (Eigen::Index i = 0; i < vecD.size(); ++i) {
      if (abs(vecD(i)) > tolerance)
        dst.row(i) /= vecD(i);
      else
        dst.row(i).setZero();
    }

    // dst = L^-T (D^-1 L^-1 P b)
    matrixL().transpose().template conjugateIf<Conjugate>().solveInPlace(dst);

    // dst = P^T (L^-T D^-1 L^-1 P b) = A^-1 b
    dst = m_transpositions.transpose() * dst;
  }
};
}  // namespace internal
#endif

/**
 * LDLT_factor is a structure that holds a matrix of type T and the
 * LDLT of its values.
 *
 * @tparam T type of elements in the matrix
 */
template <typename T, typename Enable = void>
class LDLT_factor;

/**
 * An LDLT_factor is a structure that holds a matrix of type T and the
 * LDLT of its values.
 *
 * @tparam T type of elements in the matrix
 */
template <typename T>
class LDLT_factor<T, std::enable_if_t<bool_constant<
                         is_eigen_matrix_dynamic<T>::value
                         && !is_var<scalar_type_t<T>>::value>::value>> {
#ifdef NICOSTAN_AUTO_CHUNKING
 private:
  //// (the matrix: its own storage when no bigger than min(50, chunk_size) elements or outside an evaluation; else
  ////  a block of the storage made once; its LDLT the same)
  plain_type_t<T> own_matrix_;
  Eigen::Map<plain_type_t<T>> matrix_;
  internal::ldlt_of_the_held_numbers<plain_type_t<T>> ldlt_;

 public:
  template <typename S,
            require_same_t<plain_type_t<T>, plain_type_t<S>>* = nullptr>
  explicit LDLT_factor(const S& matrix)
      : own_matrix_(),
        //// (held at every size whilst an evaluation runs; inside a chunk a named stop; its own storage only outside an
        ////  evaluation)
        //// (cut LF1: numbers inside a chunk take the store of the evaluation, as ldlt_of_the_held_numbers' held_ above;
        ////  the stop stays only for a scalar that is not a double inside a chunk off the arena)
        matrix_((::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::inside_a_chunk()
                 && !::nico::auto_chunking::buffers_go_on_the_arena()
                 && !std::is_same<typename plain_type_t<T>::Scalar, double>::value)
                    ? (::nico::auto_chunking::never_run_unchunked("LDLT_factor (its matrix inside a chunk)",
                                                                 static_cast<long>(matrix.rows() * matrix.cols())),
                       static_cast<typename plain_type_t<T>::Scalar*>(nullptr))
                    : internal::place_of_held_numbers(own_matrix_,
                                                      std::is_same<typename plain_type_t<T>::Scalar, double>::value
                                                          && (::nico::auto_chunking::buffers_go_on_the_arena()
                                                              || (::nico::auto_chunking::chunking_is_on()
                                                                  && ::nico::auto_chunking::inside_a_chunk())),
                                                      matrix.rows(),
                                                      matrix.cols()),
                matrix.rows(),
                matrix.cols()),
        ldlt_(internal::ldlt_place_filled_with(matrix_, matrix)) {}
  LDLT_factor(const LDLT_factor&) = delete;
  LDLT_factor& operator=(const LDLT_factor&) = delete;

  /**
   * Return a const reference to the underlying matrix
   */
  const auto& matrix() const { return matrix_; }

  /**
   * Return a const reference to the LDLT factor of the matrix
   */
  const auto& ldlt() const { return ldlt_; }
#else
 private:
  plain_type_t<T> matrix_;
  Eigen::LDLT<plain_type_t<T>> ldlt_;

 public:
  template <typename S,
            require_same_t<plain_type_t<T>, plain_type_t<S>>* = nullptr>
  explicit LDLT_factor(const S& matrix)
      : matrix_(matrix), ldlt_(matrix_.ldlt()) {}

  /**
   * Return a const reference to the underlying matrix
   */
  const auto& matrix() const { return matrix_; }

  /**
   * Return a const reference to the LDLT factor of the matrix
   */
  const auto& ldlt() const { return ldlt_; }
#endif
};

/**
 * Make an LDLT_factor with matrix type `plain_type_t<T>`
 *
 * @tparam T Type of matrix to take the LDLT of
 * @param A Matrix to take the LDLT of
 * @return LDLT_factor of A
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto make_ldlt_factor(const T& A) {
  return LDLT_factor<plain_type_t<T>>(A);
}

}  // namespace math
}  // namespace stan

#endif
