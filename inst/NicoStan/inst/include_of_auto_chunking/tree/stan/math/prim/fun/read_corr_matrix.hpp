#ifndef STAN_MATH_PRIM_FUN_READ_CORR_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_READ_CORR_MATRIX_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/read_corr_L.hpp>
#include <stan/math/prim/fun/multiply_lower_tri_self_transpose.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the correlation matrix of the specified dimensionality
 * corresponding to the specified canonical partial correlations.
 *
 * <p>See <code>read_corr_matrix(Array, size_t, T)</code>
 * for more information.
 *
 * @tparam T_CPCs type of the array (must be derived from \c Eigen::ArrayBase
 * and have one compile-time dimension equal to 1)
 * @param CPCs The (K choose 2) canonical partial correlations in (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @return Cholesky factor of correlation matrix for specified
 * canonical partial correlations.
 */
template <typename T_CPCs, require_eigen_vector_t<T_CPCs>* = nullptr>
Eigen::Matrix<value_type_t<T_CPCs>, -1, -1>
read_corr_matrix(const T_CPCs& CPCs, size_t K) {
  if (K == 0) {
    return {};
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/read_corr_L.hpp: read_corr_L and its product with its transpose, the
  ////  K K elements more than min(50, chunk_size) during an evaluation, the CPCs a plain column read by chunks)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T_CPCs, T_CPCs>::value
                && std::is_same<value_type_t<T_CPCs>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T_CPCs*>(nullptr),
                                                                        static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, K))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, static_cast<const T_CPCs*>(nullptr),
                                                                 static_cast<long>(K), true,
                                                                 static_cast<var*>(nullptr));
      return nico_result;
    }
  }
  //// (#3, 25 Nov, agent 063's fault: the old whole-container route is gone; no chunked route took the call, so Stan's
  ////  whole body never runs on more than min(50, chunk_size) elements (its K K output) during an evaluation)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("read_corr_matrix", static_cast<long>(K * K));
#endif
  return multiply_lower_tri_self_transpose(read_corr_L(CPCs, K));
}

/**
 * Return the correlation matrix of the specified dimensionality
 * corresponding to the specified canonical partial correlations,
 * incrementing the specified scalar reference with the log
 * absolute determinant of the Jacobian of the transformation.
 *
 * It is usually preferable to utilize the version that returns
 * the Cholesky factor of the correlation matrix rather than the
 * correlation matrix itself in statistical calculations.
 *
 * @tparam T_CPCs type of the array (must be derived from \c Eigen::ArrayBase
 * and have one compile-time dimension equal to 1)
 * @param CPCs The (K choose 2) canonical partial correlations in
 * (-1, 1).
 * @param K Dimensionality of correlation matrix.
 * @param log_prob Reference to variable to increment with the log
 * Jacobian determinant.
 * @return Correlation matrix for specified partial correlations.
 */
template <typename T_CPCs, require_eigen_vector_t<T_CPCs>* = nullptr>
Eigen::Matrix<value_type_t<T_CPCs>, -1, -1>
read_corr_matrix(const T_CPCs& CPCs, size_t K, value_type_t<T_CPCs>& log_prob) {
  if (K == 0) {
    return {};
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same, with read_corr_L's log_prob term through the route's node)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T_CPCs, T_CPCs>::value
                && std::is_same<value_type_t<T_CPCs>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, static_cast<const T_CPCs*>(nullptr),
                                                                        static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, K))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, static_cast<const T_CPCs*>(nullptr),
                                                                 static_cast<long>(K), true, &log_prob);
      return nico_result;
    }
  }
  //// (#3, 25 Nov: the same; the old whole-container route is gone, the stop before Stan's whole body)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("read_corr_matrix", static_cast<long>(K * K));
#endif
  return multiply_lower_tri_self_transpose(read_corr_L(CPCs, K, log_prob));
}

}  // namespace math
}  // namespace stan

#endif
