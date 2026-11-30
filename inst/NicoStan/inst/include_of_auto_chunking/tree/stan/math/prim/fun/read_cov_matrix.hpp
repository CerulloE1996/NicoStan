#ifndef STAN_MATH_PRIM_FUN_READ_COV_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_READ_COV_MATRIX_HPP

#include <stan/math/prim/fun/read_corr_L.hpp>
#include <stan/math/prim/fun/read_cov_L.hpp>
#include <stan/math/prim/fun/multiply_lower_tri_self_transpose.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/diag_pre_multiply.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * A generally worse alternative to call prior to evaluating the
 * density of an elliptical distribution
 *
 * @tparam T_CPCs type of \c T_CPCs vector (must be derived from \c
 * Eigen::ArrayBase and have one compile-time dimension equal to 1)
 * @tparam T_sds type of \c sds vector (must be derived from \c Eigen::ArrayBase
 * and have one compile-time dimension equal to 1)
 * @param CPCs on (-1, 1)
 * @param sds on (0, inf)
 * @param log_prob the log probability value to increment with the Jacobian
 * @return Covariance matrix for specified partial correlations.
 */
template <typename T_CPCs, typename T_sds,
          require_all_eigen_vector_t<T_CPCs, T_sds>* = nullptr,
          require_vt_same<T_CPCs, T_sds>* = nullptr>
Eigen::Matrix<value_type_t<T_CPCs>, -1, -1>
read_cov_matrix(const T_CPCs& CPCs, const T_sds& sds,
                value_type_t<T_CPCs>& log_prob) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/read_corr_L.hpp: read_cov_L with both log_prob terms and its product
  ////  with its transpose, the K K elements more than min(50, chunk_size) during an evaluation, the CPCs and the sds
  ////  plain columns read by chunks; the result an empty matrix the engine then holds over two stores)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T_CPCs, T_sds>::value
                && std::is_same<value_type_t<T_CPCs>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, static_cast<long>(sds.rows()))) {
      std::decay_t<decltype(read_corr_L(CPCs, sds.rows()))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, &sds,
                                                                 static_cast<long>(sds.rows()), true, &log_prob);
      return nico_result;
    }
  }
#endif
  Eigen::Matrix<value_type_t<T_CPCs>, -1, -1> L
      = read_cov_L(CPCs, sds, log_prob);
  return multiply_lower_tri_self_transpose(L);
}

/**
 * Builds a covariance matrix from CPCs and standard deviations
 *
 * @tparam T_CPCs type of \c T_CPCs vector (must be derived from \c
 * Eigen::ArrayBase and have one compile-time dimension equal to 1)
 * @tparam T_sds type of \c sds vector (must be derived from \c Eigen::ArrayBase
 * and have one compile-time dimension equal to 1)
 * @param CPCs in (-1, 1)
 * @param sds in (0, inf)
 */
template <typename T_CPCs, typename T_sds,
          require_all_eigen_vector_t<T_CPCs, T_sds>* = nullptr,
          require_vt_same<T_CPCs, T_sds>* = nullptr>
Eigen::Matrix<value_type_t<T_CPCs>, -1, -1>
read_cov_matrix(const T_CPCs& CPCs, const T_sds& sds) {
  size_t K = sds.rows();
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same, with no log_prob: diag(sds) read_corr_L(CPCs, K) and its product with its transpose)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T_CPCs, T_sds>::value
                && std::is_same<value_type_t<T_CPCs>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, sds.rows()))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, &sds, static_cast<long>(K), true,
                                                                 static_cast<var*>(nullptr));
      return nico_result;
    }
  }
  if constexpr (!is_constant_all<T_CPCs, T_sds>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()) {
      auto L_corr = read_corr_L(CPCs, K);
      if constexpr (std::is_same<std::decay_t<T_sds>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        return multiply_lower_tri_self_transpose(diag_pre_multiply(sds, L_corr));
      } else {
        return multiply_lower_tri_self_transpose(
            diag_pre_multiply(sds.matrix(), L_corr));
      }
    }
  }
#endif
  Eigen::DiagonalMatrix<value_type_t<T_CPCs>, -1> D(K);
  D.diagonal() = sds;
  Eigen::Matrix<value_type_t<T_CPCs>, -1, -1> L
      = D * read_corr_L(CPCs, K);
  return multiply_lower_tri_self_transpose(L);
}

}  // namespace math
}  // namespace stan

#endif
