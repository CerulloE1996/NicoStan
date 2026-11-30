#ifndef STAN_MATH_REV_CONSTRAINT_COV_MATRIX_CONSTRAIN_LKJ_HPP
#define STAN_MATH_REV_CONSTRAINT_COV_MATRIX_CONSTRAIN_LKJ_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/constraint/corr_constrain.hpp>
#include <stan/math/prim/constraint/positive_constrain.hpp>
#include <stan/math/prim/fun/read_cov_matrix.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/constraint/corr_constrain.hpp>
#include <stan/math/prim/constraint/cov_matrix_constrain_lkj.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_lkj_declared.hpp>
#include <type_traits>

//// (an x whose k k elements are bigger than min(50, chunk_size), cut, that cannot be read by chunks: never Stan's
////  whole-size body, a named error instead, his rules B03 / G04)
#define NICO_A_COV_MATRIX_LKJ_THAT_CANNOT_RUN_BY_CHUNKS(K)                                                     \
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(K) * static_cast<long>(K))                 \
      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K) * static_cast<long>(K))) {                 \
    throw std::domain_error(                                                                                 \
        "auto-chunking: cov_matrix_constrain_lkj of an x the engine holds for another operation cannot run " \
        "by chunks yet (elements bigger than min(50, chunk_size))");                                          \
  }
#endif

namespace stan {
namespace math {

/**
 * Return the covariance matrix of the specified dimensionality
 * derived from constraining the specified vector of unconstrained
 * values.  The input vector must be of length \f$k \choose 2 +
 * k\f$.  The first \f$k \choose 2\f$ values in the input
 * represent unconstrained (partial) correlations and the last
 * \f$k\f$ are unconstrained standard deviations of the dimensions.
 *
 * <p>The transform scales the correlation matrix transform defined
 * in <code>corr_matrix_constrain(Matrix, size_t)</code>
 * with the constrained deviations.
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations.
 * @param k Dimensionality of returned covariance matrix.
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <typename T, require_var_vector_t<T>* = nullptr>
var_value<Eigen::MatrixXd> cov_matrix_constrain_lkj(const T& x, size_t k) {
  size_t k_choose_2 = (k * (k - 1)) / 2;
  return read_cov_matrix(corr_constrain(x.head(k_choose_2)),
                         positive_constrain(x.tail(k)));
}

/**
 * Return the covariance matrix of the specified dimensionality
 * derived from constraining the specified vector of unconstrained
 * values and increment the specified log probability reference
 * with the log absolute Jacobian determinant.
 *
 * <p>The transform is defined as for
 * <code>cov_matrix_constrain(Matrix, size_t)</code>.
 *
 * <p>The log absolute Jacobian determinant is derived by
 * composing the log absolute Jacobian determinant for the
 * underlying correlation matrix as defined in
 * <code>cov_matrix_constrain(Matrix, size_t, T&)</code> with
 * the Jacobian of the transform of the correlation matrix
 * into a covariance matrix by scaling by standard deviations.
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations.
 * @param k Dimensionality of returned covariance matrix.
 * @param lp Log probability reference to increment.
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <typename T, require_var_vector_t<T>* = nullptr>
var_value<Eigen::MatrixXd> cov_matrix_constrain_lkj(const T& x, size_t k,
                                                    scalar_type_t<T>& lp) {
  size_t k_choose_2 = (k * (k - 1)) / 2;
  return read_cov_matrix(corr_constrain(x.head(k_choose_2)),
                         positive_constrain(x.tail(k)), lp);
}

#ifdef NICOSTAN_AUTO_CHUNKING
//// (auto-chunking: stock runs a plain column of vars x through
////  stan/math/prim/constraint/cov_matrix_constrain_lkj.hpp; this entry runs that body chunk by chunk,
////  NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_lkj.hpp, when the k k elements are bigger than
////  min(50, chunk_size), cut, and x is read by chunks; an x of that size that cannot be read by chunks is a named
////  error; a smaller one is stock's prim body)
template <bool Jacobian, typename S, require_var_t<S>* = nullptr>
inline auto cov_matrix_constrain_lkj(const Eigen::Matrix<S, -1, 1>& x, size_t k, S& lp) {
  using column_of_vars = std::decay_t<decltype(x)>;
  if (::nico::chunked_functions::cov_matrix_lkj_runs_by_chunks(x, static_cast<long>(k))) {
    return ::nico::chunked_functions::cov_matrix_constrain_lkj_returned_by_chunks<Jacobian>(
        x, static_cast<long>(k), &lp);
  }
  NICO_A_COV_MATRIX_LKJ_THAT_CANNOT_RUN_BY_CHUNKS(k)
  return cov_matrix_constrain_lkj<Jacobian, column_of_vars>(x, k, lp);
}
#endif

}  // namespace math
}  // namespace stan

#endif
