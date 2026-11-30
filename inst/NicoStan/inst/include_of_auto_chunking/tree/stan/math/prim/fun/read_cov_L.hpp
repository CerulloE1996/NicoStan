#ifndef STAN_MATH_PRIM_FUN_READ_COV_L_HPP
#define STAN_MATH_PRIM_FUN_READ_COV_L_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/read_corr_L.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/constants.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/diag_pre_multiply.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * This is the function that should be called prior to evaluating
 * the density of any elliptical distribution
 *
 * @tparam T_CPCs type of \c T_CPCs vector (must be derived from \c
 * Eigen::ArrayBase and have one compile-time dimension equal to 1)
 * @tparam T_sds type of \c sds vector (must be derived from \c Eigen::ArrayBase
 * and have one compile-time dimension equal to 1)
 * @param CPCs on (-1, 1)
 * @param sds on (0, inf)
 * @param log_prob the log probability value to increment with the Jacobian
 * @return Cholesky factor of covariance matrix for specified
 * partial correlations.
 */
template <typename T_CPCs, typename T_sds,
          require_all_eigen_vector_t<T_CPCs, T_sds>* = nullptr,
          require_vt_same<T_CPCs, T_sds>* = nullptr>
Eigen::Matrix<value_type_t<T_CPCs>, -1, -1> read_cov_L(
    const T_CPCs& CPCs, const T_sds& sds, value_type_t<T_CPCs>& log_prob) {
  size_t K = sds.rows();
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/read_corr_L.hpp: read_cov_L's log_prob term, read_corr_L with its
  ////  log_prob term, and diag(sds) L, the K K elements more than min(50, chunk_size) during an evaluation, the CPCs
  ////  and the sds plain columns read by chunks; the result an empty matrix the engine then holds over two stores)
  if constexpr (::nico::chunked_functions::read_of_a_correlation_has_a_chunked_route<T_CPCs, T_sds>::value
                && std::is_same<value_type_t<T_CPCs>, var>::value) {
    if (::nico::chunked_functions::read_of_a_correlation_runs_by_chunks(CPCs, &sds, static_cast<long>(K))) {
      std::decay_t<decltype(read_corr_L(CPCs, K))> nico_result;
      ::nico::chunked_functions::read_of_a_correlation_by_chunks(nico_result, CPCs, &sds, static_cast<long>(K), false,
                                                                 &log_prob);
      return nico_result;
    }
  }
  //// (cut WB8: no chunked route took the call: Stan's own whole body, its K x K result, never runs above min(49,
  ////  chunk_size) elements outside a chunk; the named stop, RA4 form)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("read_cov_L", static_cast<long>(K) * static_cast<long>(K));
#endif
  // adjust due to transformation from correlations to covariances
  log_prob += (sum(log(sds)) + LOG_TWO) * K;
//// (cut WB8: diag_pre_multiply in place of stock's sds.asDiagonal() * b, another chain than stock's (A1); kept, never
//// compiled)
#if 0
  if constexpr (!is_constant_all<T_CPCs, T_sds>::value) {
    if (::nico::auto_chunking::buffers_go_on_the_arena()
        && ::nico::auto_chunking::more_than_one_chunk()) {
      auto L_corr = read_corr_L(CPCs, K, log_prob);
      if constexpr (std::is_same<std::decay_t<T_sds>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        return diag_pre_multiply(sds, L_corr);
      } else {
        return diag_pre_multiply(sds.matrix(), L_corr);
      }
    }
  }
#endif
  return make_holder(
      [](const auto& b, const auto& sds) {
        return sds.matrix().asDiagonal() * b;
      },
      read_corr_L(CPCs, K, log_prob), to_ref(sds));
}

}  // namespace math
}  // namespace stan

#endif
