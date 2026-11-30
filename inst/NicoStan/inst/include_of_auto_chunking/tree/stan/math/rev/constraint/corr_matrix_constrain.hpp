#ifndef STAN_MATH_REV_CONSTRAINT_CORR_MATRIX_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_CORR_MATRIX_CONSTRAIN_HPP

#include <stan/math/rev/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/constraint/corr_constrain.hpp>
#include <stan/math/prim/fun/read_corr_matrix.hpp>
#include <stdexcept>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/constraint/corr_constrain.hpp>
#include <stan/math/prim/constraint/corr_matrix_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <type_traits>

//// (an x whose K K elements are bigger than min(50, chunk_size), cut, that cannot be read by chunks: never Stan's
////  whole-size body, a named error instead, his rules B03 / G04)
#define NICO_A_CORR_MATRIX_THAT_CANNOT_RUN_BY_CHUNKS(K)                                                     \
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(K) * static_cast<long>(K))              \
      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K) * static_cast<long>(K))) {              \
    throw std::domain_error(                                                                              \
        "auto-chunking: corr_matrix_constrain of an x the engine holds for another operation cannot run " \
        "by chunks yet (elements bigger than min(50, chunk_size))");                                       \
  }
#endif

namespace stan {
namespace math {

/**
 * Return the correlation matrix of the specified dimensionality
 * derived from the specified vector of unconstrained values.  The
 * input vector must be of length \f${k \choose 2} =
 * \frac{k(k-1)}{2}\f$.  The values in the input vector represent
 * unconstrained (partial) correlations among the dimensions.
 *
 * <p>The transform based on partial correlations is as specified
 * in
 *
 * <ul><li> Lewandowski, Daniel, Dorota Kurowicka, and Harry
 * Joe. 2009.  Generating random correlation matrices based on
 * vines and extended onion method.  <i>Journal of Multivariate
 * Analysis</i> <b>100</b>:1989–-2001.  </li></ul>
 *
 * <p>The free vector entries are first constrained to be
 * valid correlation values using <code>corr_constrain(T)</code>.
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param x Vector of unconstrained partial correlations.
 * @param k Dimensionality of returned correlation matrix.
 * @throw std::invalid_argument if x is not a valid correlation
 * matrix.
 */
template <typename T, require_var_vector_t<T>* = nullptr>
var_value<Eigen::MatrixXd> corr_matrix_constrain(const T& x, Eigen::Index k) {
  Eigen::Index k_choose_2 = (k * (k - 1)) / 2;
  check_size_match("cov_matrix_constrain", "x.size()", x.size(), "k_choose_2",
                   k_choose_2);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value column: the engine has no chunk read of a var_value operand for this route yet, so Stan's own
  ////  whole body never runs above min(50, chunk_size) elements: a named error instead)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_matrix_constrain",
                                                                static_cast<long>(k) * static_cast<long>(k));
#endif
  return read_corr_matrix(corr_constrain(x), k);
}

/**
 * Return the correlation matrix of the specified dimensionality
 * derived from the specified vector of unconstrained values.  The
 * input vector must be of length \f${k \choose 2} =
 * \frac{k(k-1)}{2}\f$.  The values in the input vector represent
 * unconstrained (partial) correlations among the dimensions.
 *
 * <p>The transform is as specified for
 * <code>corr_matrix_constrain(Matrix, size_t)</code>; the
 * paper it cites also defines the Jacobians for correlation inputs,
 * which are composed with the correlation constrained Jacobians
 * defined in <code>corr_constrain(T, double)</code> for
 * this function.
 *
 * @tparam T type of input vector (must be a `var_value<S>` where `S`
 *  inherits from EigenBase)
 * @param x Vector of unconstrained partial correlations.
 * @param k Dimensionality of returned correlation matrix.
 * @param lp Log probability reference to increment.
 */
template <typename T, require_var_vector_t<T>* = nullptr>
var_value<Eigen::MatrixXd> corr_matrix_constrain(const T& x, Eigen::Index k,
                                                 scalar_type_t<T>& lp) {
  Eigen::Index k_choose_2 = (k * (k - 1)) / 2;
  check_size_match("cov_matrix_constrain", "x.size()", x.size(), "k_choose_2",
                   k_choose_2);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as the entry above)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_matrix_constrain",
                                                                static_cast<long>(k) * static_cast<long>(k));
#endif
  return read_corr_matrix(corr_constrain(x, lp), k, lp);
}

#ifdef NICOSTAN_AUTO_CHUNKING
//// (auto-chunking: stock runs a plain column of vars x through stan/math/prim/constraint/corr_matrix_constrain.hpp;
////  this entry runs that body chunk by chunk, NicoStan/auto_chunking_in_var/functions/corr_matrix_constrain.hpp, when
////  the k k elements are bigger than min(50, chunk_size), cut, and x is read by chunks; an x of that size that cannot
////  be read by chunks is a named error; a smaller one is stock's prim body)
template <bool Jacobian, typename S, require_var_t<S>* = nullptr>
inline auto corr_matrix_constrain(const Eigen::Matrix<S, -1, 1>& x, Eigen::Index k, S& lp) {
  using column_of_vars = std::decay_t<decltype(x)>;
  if (::nico::chunked_functions::corr_matrix_runs_by_chunks(x, k)) {
    return ::nico::chunked_functions::corr_matrix_constrain_returned_by_chunks<Jacobian>(x, k, &lp);
  }
  NICO_A_CORR_MATRIX_THAT_CANNOT_RUN_BY_CHUNKS(k)
  return corr_matrix_constrain<Jacobian, column_of_vars>(x, k, lp);
}
#endif

}  // namespace math
}  // namespace stan

#endif
