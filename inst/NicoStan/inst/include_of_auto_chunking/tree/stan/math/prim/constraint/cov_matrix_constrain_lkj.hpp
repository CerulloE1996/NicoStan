#ifndef STAN_MATH_PRIM_CONSTRAINT_COV_MATRIX_CONSTRAIN_LKJ_HPP
#define STAN_MATH_PRIM_CONSTRAINT_COV_MATRIX_CONSTRAIN_LKJ_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/constraint/corr_constrain.hpp>
#include <stan/math/prim/constraint/positive_constrain.hpp>
#include <stan/math/prim/fun/read_cov_matrix.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cov_matrix_constrain_lkj_declared.hpp>
#include <type_traits>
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
 * @tparam T type of the vector (must be derived from \c Eigen::MatrixBase and
 * have one compile-time dimension equal to 1)
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations.
 * @param k Dimensionality of returned covariance matrix.
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <typename T, require_eigen_vector_t<T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, Eigen::Dynamic, Eigen::Dynamic>
cov_matrix_constrain_lkj(const T& x, size_t k) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 030, 25 Nov: a plain column of vars whose k k elements are bigger than min(50, chunk_size) runs Stan's own
  ////  body chunk by chunk, functions/cov_matrix_constrain_lkj.hpp, no Jacobian, as this overload; any other call of
  ////  that size stops, never Stan's whole body)
  if constexpr (is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, Eigen::Matrix<value_type_t<T>, -1, 1>>::value) {
    if (::nico::chunked_functions::cov_matrix_lkj_runs_by_chunks(x, static_cast<long>(k))) {
      return ::nico::chunked_functions::cov_matrix_constrain_lkj_returned_by_chunks<false>(
          x, static_cast<long>(k), nullptr);
    }
  }
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "cov_matrix_constrain_lkj", static_cast<long>(k) * static_cast<long>(k));
#endif
  size_t k_choose_2 = (k * (k - 1)) / 2;
  const auto& x_ref = to_ref(x);
  return read_cov_matrix(corr_constrain(x_ref.head(k_choose_2)),
                         positive_constrain(x_ref.tail(k)));
}

/**
 * Return the covariance matrix of the specified dimensionality
 * derived from constraining the specified vector of unconstrained
 * values and increment the specified log probability reference
 * with the log absolute Jacobian determinant.
 *
 * @tparam T type of the vector (must be derived from \c Eigen::MatrixBase and
 * have one compile-time dimension equal to 1)
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations.
 * @param k Dimensionality of returned covariance matrix.
 * @param lp Log probability reference to increment.
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <typename T, require_eigen_vector_t<T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, Eigen::Dynamic, Eigen::Dynamic>
cov_matrix_constrain_lkj(const T& x, size_t k, return_type_t<T>& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 030, 25 Nov: as above, with the Jacobian terms added into lp, as this overload)
  if constexpr (is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, Eigen::Matrix<value_type_t<T>, -1, 1>>::value) {
    if (::nico::chunked_functions::cov_matrix_lkj_runs_by_chunks(x, static_cast<long>(k))) {
      return ::nico::chunked_functions::cov_matrix_constrain_lkj_returned_by_chunks<true>(
          x, static_cast<long>(k), &lp);
    }
  }
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "cov_matrix_constrain_lkj", static_cast<long>(k) * static_cast<long>(k));
#endif
  size_t k_choose_2 = (k * (k - 1)) / 2;
  const auto& x_ref = x;
  return read_cov_matrix(corr_constrain(x_ref.head(k_choose_2)),
                         positive_constrain(x_ref.tail(k)), lp);
}

/**
 * Return the covariance matrix of the specified dimensionality derived from
 * constraining the specified vector of unconstrained values. If the `Jacobian`
 * parameter is `true`, the log density accumulator is incremented with the log
 * absolute Jacobian determinant of the transform.  All of the transforms are
 * specified with their Jacobians in the *Stan Reference Manual* chapter
 * Constraint Transforms.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T A type inheriting from `Eigen::DenseBase` or a `var_value` with
 *  inner type inheriting from `Eigen::DenseBase` with compile time rows or
 * columns equal to 1
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations
 * @param k Dimensionality of returned covariance matrix
 * @param[in, out] lp log density accumulator
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <bool Jacobian, typename T, require_not_std_vector_t<T>* = nullptr>
inline auto cov_matrix_constrain_lkj(const T& x, size_t k,
                                     return_type_t<T>& lp) {
  if (Jacobian) {
    return cov_matrix_constrain_lkj(x, k, lp);
  } else {
    return cov_matrix_constrain_lkj(x, k);
  }
}

/**
 * Return the covariance matrix of the specified dimensionality derived from
 * constraining the specified vector of unconstrained values. If the `Jacobian`
 * parameter is `true`, the log density accumulator is incremented with the log
 * absolute Jacobian determinant of the transform.  All of the transforms are
 * specified with their Jacobians in the *Stan Reference Manual* chapter
 * Constraint Transforms.
 *
 * @tparam Jacobian if `true`, increment log density accumulator with log
 * absolute Jacobian determinant of constraining transform
 * @tparam T A standard vector with inner type inheriting from
 * `Eigen::DenseBase` or a `var_value` with inner type inheriting from
 * `Eigen::DenseBase` with compile time rows or columns equal to 1
 * @param x Input vector of unconstrained partial correlations and
 * standard deviations
 * @param k Dimensionality of returned covariance matrix
 * @param[in, out] lp log density accumulator
 * @return Covariance matrix derived from the unconstrained partial
 * correlations and deviations.
 */
template <bool Jacobian, typename T, require_std_vector_t<T>* = nullptr>
inline auto cov_matrix_constrain_lkj(const T& x, size_t k,
                                     return_type_t<T>& lp) {
  return apply_vector_unary<T>::apply(x, [&lp, k](auto&& v) {
    return cov_matrix_constrain_lkj<Jacobian>(v, k, lp);
  });
}

}  // namespace math
}  // namespace stan

#endif
